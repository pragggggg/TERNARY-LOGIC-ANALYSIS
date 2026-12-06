// =============================================================================
//  bct_2.cpp  --  Software-emulated Binary-Encoded Ternary (BCT) core
//  5 balanced trits {-1,0,+1} packed into one 8-bit register.
//  Phase 5 adds: contiguous cache-line-aligned TritVector, SWAR/AVX2 batch ops.
//
//  Build:  g++ -O2 -std=c++17 -o bct_2 bct_2.cpp     (no special flags: AVX2 is
//          compiled via function-level target attributes and chosen at runtime)
//  Run:    ./bct_2            (all phases)
//          ./bct_2 --table    (also dump the full 256-entry state table)
//          ./bct_2 --no-bench (tests only; fast, good under sanitizers)
// =============================================================================
#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <new>
#include <numeric>
#include<optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
#define BCT_X86 1
#include <immintrin.h>
#else
#define BCT_X86 0
#endif

namespace bct {
using u8 = uint8_t;
using i8 = int8_t;

// =============================================================================
// PHASE 1 -- Mathematical model & state mapping
// =============================================================================
// A 5-trit balanced-ternary word  t4 t3 t2 t1 t0  (each in {-1,0,+1}) has value
//        V = sum_i t_i * 3^i            range [-121, +121]   (243 values)
// because 1+3+9+27+81 = 121.
//
// ENCODING: raw byte = V + 121   (offset-binary / "biased" encoding)
//   * It is exactly the radix-3 index sum_i (t_i + 1) * 3^i, i.e. each trit
//     is shifted to a digit {0,1,2}. So it is simultaneously a positional
//     base-3 packing AND an ordinary monotonic binary integer.
//   * Consequence: valid words are raw 0..242, spare states are raw 243..255.
//     "Is this a fault?" is ONE unsigned compare:  raw > 242.
//   * Consequence: ADD/SUB/NEG on the biased form need no re-packing.
constexpr int TRITS = 5;
constexpr int BIAS = 121;
constexpr int NSTATES = 243;

// The 13 spare states. 243..250 are "error class" (sticky, they propagate
// through arithmetic like IEEE NaN); 251..255 are flag / trap codes.
enum Code : u8 {
  NaR = 243,          // Not-a-Real: poisoned result, propagates
  OVF_POS = 244,      // overflow  (> +121)
  OVF_NEG = 245,      // underflow (< -121)
  DIV_ZERO = 246,     // division by zero
  ILLEGAL_INSTR = 247,// undefined opcode
  ILLEGAL_ENC = 248,  // flag/trap code used as an arithmetic operand
  BUS_FAULT = 249,    // PC / address out of range
  STACK_FAULT = 250,  // reserved: stack over/underflow
  CARRY_POS = 251,    // status flag: last arithmetic op carried out +
  CARRY_NEG = 252,    // status flag: last arithmetic op carried out -
  SYSCALL = 253,      // trap: system call request
  BREAKPOINT = 254,   // trap: debugger breakpoint
  HALT_TRAP = 255     // trap: machine halt
};
constexpr bool valid(u8 b) { return b < NSTATES; }
constexpr bool is_error_code(u8 b) { return b >= NaR && b <= STACK_FAULT; }
constexpr int value(u8 b) { return int(b) - BIAS; }  // only for valid(b)
// Saturating-to-fault conversion: out-of-range ints become OVF codes.
constexpr u8 from_int(int v) { return v > 121 ? OVF_POS : v < -121 ? OVF_NEG : u8(v + BIAS); }

inline const char* code_name(u8 b) {
  static const char* n[13] = {"NaR",       "OVF_POS",  "OVF_NEG",  "DIV_ZERO", "ILLEGAL_INSTR",
                              "ILLEGAL_ENC", "BUS_FAULT", "STACK_FAULT", "CARRY_POS",
                              "CARRY_NEG", "SYSCALL",  "BREAKPOINT", "HALT_TRAP"};
  return b >= NaR ? n[b - NaR] : "VALID";
}

using Trits = std::array<i8, TRITS>;  // index 0 = least-significant trit

// raw byte -> 5 trits (balanced-ternary digit extraction)
inline Trits to_trits(u8 b) {
  int v = value(b);
  Trits t{};
  for (int i = 0; i < TRITS; i++) {
    int r = ((v % 3) + 3) % 3;          // 0,1,2
    if (r == 2) { t[i] = -1; v = (v + 1) / 3; }  // digit 2 == -1 with carry
    else        { t[i] = i8(r); v = (v - r) / 3; }
  }
  return t;
}
inline u8 from_trits(const Trits& t) {
  int v = 0, p = 1;
  for (int i = 0; i < TRITS; i++) { v += t[i] * p; p *= 3; }
  return u8(v + BIAS);
}
inline std::string trit_str(u8 b) {  // MSB first, '-', '0', '+'
  Trits t = to_trits(b);
  std::string s;
  for (int i = TRITS - 1; i >= 0; i--) s += (t[i] < 0 ? '-' : t[i] > 0 ? '+' : '0');
  return s;
}
inline std::string bin_str(u8 b) {
  std::string s;
  for (int i = 7; i >= 0; i--) s += ((b >> i) & 1) ? '1' : '0';
  return s;
}

// ---- per-trit gate primitives (balanced ternary logic) ----------------------
inline int g_sti(int x) { return -x; }                 // simple inverter
inline int g_nti(int x) { return x < 0 ? 1 : -1; }     // negative threshold inv.
inline int g_pti(int x) { return x > 0 ? -1 : 1; }     // positive threshold inv.

// =============================================================================
// PHASE 2a -- Lookup tables (the "hardware" of the emulated ALU)
// =============================================================================
// All binary ops are 256x256 byte tables indexed by (a<<8)|b. They cover the
// spare states too, so FAULT PROPAGATION is baked into the table:
//   - either operand an error code  -> result = that error code (a first)
//   - either operand a flag/trap    -> result = ILLEGAL_ENC
//   - otherwise compute; out-of-range -> OVF_POS / OVF_NEG; x/0 -> DIV_ZERO
enum BinIdx { B_ADD, B_SUB, B_MUL, B_DIV, B_TMIN, B_TMAX, B_COUNT };
enum UnIdx { U_STI, U_NTI, U_PTI, U_COUNT };

struct alignas(64) Tables {  // 64-byte aligned: tables start on a cache-line boundary
  u8 un[U_COUNT][256];
  u8 bin[B_COUNT][65536];

  static int special1(u8 a) {
    if (valid(a)) return -1;
    return is_error_code(a) ? a : ILLEGAL_ENC;
  }
  static int special2(u8 a, u8 b) {
    if (valid(a) && valid(b)) return -1;
    if (is_error_code(a)) return a;
    if (is_error_code(b)) return b;
    return ILLEGAL_ENC;
  }
  Tables() {
    for (int a = 0; a < 256; a++) {
      for (int k = 0; k < U_COUNT; k++) {
        int sp = special1(u8(a));
        if (sp >= 0) { un[k][a] = u8(sp); continue; }
        Trits t = to_trits(u8(a));
        for (auto& x : t) x = i8(k == U_STI ? g_sti(x) : k == U_NTI ? g_nti(x) : g_pti(x));
        un[k][a] = from_trits(t);
      }
      for (int b = 0; b < 256; b++) {
        int idx = (a << 8) | b, sp = special2(u8(a), u8(b));
        for (int op = 0; op < B_COUNT; op++) {
          if (sp >= 0) { bin[op][idx] = u8(sp); continue; }
          int va = value(u8(a)), vb = value(u8(b));
          switch (op) {
            case B_ADD: bin[op][idx] = from_int(va + vb); break;
            case B_SUB: bin[op][idx] = from_int(va - vb); break;
            case B_MUL: bin[op][idx] = from_int(va * vb); break;
            case B_DIV: bin[op][idx] = vb == 0 ? u8(DIV_ZERO) : from_int(va / vb); break;
            default: {  // TMIN / TMAX are TRIT-WISE (not integer min/max!)
              Trits ta = to_trits(u8(a)), tb = to_trits(u8(b)), t{};
              for (int i = 0; i < TRITS; i++)
                t[i] = op == B_TMIN ? std::min(ta[i], tb[i]) : std::max(ta[i], tb[i]);
              bin[op][idx] = from_trits(t);
            }
          }
        }
      }
    }
  }
};
inline const Tables& tables() { static const Tables t; return t; }

// ---- 5-trit register: thin value wrapper over the 8-bit container ----------
struct Trit5 {
  u8 raw = BIAS;  // default = 0
  static Trit5 of(int v) { return Trit5{from_int(v)}; }
  bool ok() const { return valid(raw); }
  int value() const { return bct::value(raw); }
  Trits trits() const { return to_trits(raw); }
};
#define BCT_BIN(name, idx) \
  inline Trit5 name(Trit5 a, Trit5 b) { return Trit5{tables().bin[idx][(a.raw << 8) | b.raw]}; }
BCT_BIN(add, B_ADD) BCT_BIN(sub, B_SUB) BCT_BIN(mul, B_MUL) BCT_BIN(div, B_DIV)
BCT_BIN(tmin, B_TMIN) BCT_BIN(tmax, B_TMAX)
inline Trit5 sti(Trit5 a) { return Trit5{tables().un[U_STI][a.raw]}; }
inline Trit5 nti(Trit5 a) { return Trit5{tables().un[U_NTI][a.raw]}; }
inline Trit5 pti(Trit5 a) { return Trit5{tables().un[U_PTI][a.raw]}; }

// =============================================================================
// PHASE 2b -- ISA & emulator core
// =============================================================================
enum class Op : u8 {
  NOP, LDI, MOV, ADD, SUB, MUL, DIV, TMIN, TMAX, STI, NTI, PTI,
  BEQZ, JMP, LD, ST, CALL, RET, SYS, BRK, HALT
};
inline const char* op_name(Op o) {
  static const char* n[] = {"NOP", "LDI", "MOV", "ADD", "SUB", "MUL", "DIV", "TMIN", "TMAX",
                            "STI", "NTI", "PTI", "BEQZ", "JMP", "LD", "ST", "CALL", "RET",
                            "SYS", "BRK", "HALT"};
  return size_t(o) < sizeof(n) / sizeof(*n) ? n[size_t(o)] : "???";
}
inline int bin_index(Op o) {
  switch (o) {
    case Op::ADD: return B_ADD;  case Op::SUB: return B_SUB;  case Op::MUL: return B_MUL;
    case Op::DIV: return B_DIV;  case Op::TMIN: return B_TMIN; case Op::TMAX: return B_TMAX;
    default: return -1;
  }
}
inline int un_index(Op o) {
  switch (o) {
    case Op::STI: return U_STI; case Op::NTI: return U_NTI; case Op::PTI: return U_PTI;
    default: return -1;
  }
}

struct Instr {
  Op op = Op::NOP;
  u8 rd = 0, ra = 0, rb = 0;
  int imm = 0;  // LDI immediate; BEQZ/JMP/CALL absolute instruction index
};

// TDM is word-addressed: one byte stores one packed 5-trit BCT word.
class TernaryMemory {
 public:
  explicit TernaryMemory(size_t words = 4096, u8 fill = BIAS) : bytes_(words, fill) {}
  size_t size() const noexcept { return bytes_.size(); }
  u8 load(size_t address) const {
    if (address >= bytes_.size()) throw std::out_of_range("TDM load address");
    return bytes_[address];
  }
  void store(size_t address, u8 raw) {
    if (address >= bytes_.size()) throw std::out_of_range("TDM store address");
    bytes_[address] = raw;
  }
 private:
  std::vector<u8> bytes_;
};
inline std::string disasm(const Instr& i) {
  char b[64];
  switch (i.op) {
    case Op::LDI:  snprintf(b, sizeof b, "LDI  r%d, %d", i.rd, i.imm); break;
    case Op::MOV: case Op::STI: case Op::NTI: case Op::PTI:
    case Op::LD: case Op::ST:
                   snprintf(b, sizeof b, "%-4s r%d, [r%d]", op_name(i.op), i.rd, i.ra); break;
    case Op::CALL: snprintf(b, sizeof b, "CALL @%d", i.imm); break;
    case Op::RET: snprintf(b, sizeof b, "RET"); break;
    case Op::BEQZ: snprintf(b, sizeof b, "BEQZ r%d, @%d", i.ra, i.imm); break;
    case Op::JMP:  snprintf(b, sizeof b, "JMP  @%d", i.imm); break;
    case Op::NOP: case Op::SYS: case Op::BRK: case Op::HALT:
                   snprintf(b, sizeof b, "%s", op_name(i.op)); break;
    default:       snprintf(b, sizeof b, "%-4s r%d, r%d, r%d", op_name(i.op), i.rd, i.ra, i.rb);
  }
  return b;
}

constexpr int NREGS = 9;  // 3^2 physical registers, because why not
enum class TrapAction { Resume, Halt };
struct Cpu;
using TrapHandler = TrapAction (*)(Cpu&, u8 code, size_t pc);

struct Cpu {
  u8 reg[NREGS];
  u8 flags = BIAS;        // 0 = clear, CARRY_POS / CARRY_NEG after arithmetic overflow
  size_t pc = 0;
  TernaryMemory tdm;
  size_t sp = 0;             // next free word; stack grows toward address 0
  uint64_t retired = 0;
  bool halted = false;
  uint32_t trap_count[13] = {};
  struct Fault { size_t pc; u8 code; };
  std::vector<Fault> log;
  TrapHandler handlers[13];

  // Default policy: arithmetic faults are sticky and execution resumes (like
  // IEEE quiet NaN); structural faults halt the machine.
  static TrapAction default_handler(Cpu&, u8 code, size_t) {
    switch (code) {
      case ILLEGAL_INSTR: case ILLEGAL_ENC: case BUS_FAULT: case STACK_FAULT: case HALT_TRAP:
        return TrapAction::Halt;
      default: return TrapAction::Resume;
    }
  }
  explicit Cpu(size_t memory_words = 4096) : tdm(memory_words), sp(memory_words) {
    for (auto& r : reg) r = BIAS;
    for (auto& h : handlers) h = default_handler;
  }
  void set_handler(u8 code, TrapHandler h) { handlers[code - NaR] = h; }

  void trap(u8 code) {
    trap_count[code - NaR]++;
    if (log.size() < 1024) log.push_back({pc, code});
    if (handlers[code - NaR](*this, code, pc) == TrapAction::Halt) halted = true;
  }

  void run(const std::vector<Instr>& prog, uint64_t max_steps = 100000000ULL) {
    const Tables& T = tables();
    halted = false;
    pc = 0;
    while (!halted && max_steps--) {
      if (pc >= prog.size()) { trap(BUS_FAULT); break; }
      const Instr& in = prog[pc];
      size_t next = pc + 1;
      retired++;
      u8 r;
      int bi, ui;
      if ((bi = bin_index(in.op)) >= 0) {
        r = T.bin[bi][(reg[in.ra] << 8) | reg[in.rb]];
        reg[in.rd] = r;
        if (bi <= B_MUL)  // ADD/SUB/MUL update the carry flag register
          flags = r == OVF_POS ? u8(CARRY_POS) : r == OVF_NEG ? u8(CARRY_NEG) : u8(BIAS);
        if (r >= NSTATES) trap(r);        // <-- the one-compare fault check
      } else if ((ui = un_index(in.op)) >= 0) {
        r = T.un[ui][reg[in.ra]];
        reg[in.rd] = r;
        if (r >= NSTATES) trap(r);
      } else {
        switch (in.op) {
          case Op::NOP: break;
          case Op::LDI: r = from_int(in.imm); reg[in.rd] = r; if (r >= NSTATES) trap(r); break;
          case Op::MOV: r = reg[in.ra]; reg[in.rd] = r; if (r >= NSTATES) trap(r); break;
          case Op::BEQZ: {
            u8 c = reg[in.ra];
            if (!valid(c)) trap(is_error_code(c) ? c : u8(ILLEGAL_ENC));  // branch on fault
            else if (c == BIAS) next = size_t(in.imm);
            break;
          }
          case Op::JMP: next = size_t(in.imm); break;
          case Op::LD: {
            const u8 ar = reg[in.ra];
            if (!valid(ar)) { trap(is_error_code(ar) ? ar : u8(ILLEGAL_ENC)); break; }
            const int addr = value(ar);
            if (addr < 0 || size_t(addr) >= tdm.size()) { trap(BUS_FAULT); break; }
            r = tdm.load(size_t(addr)); reg[in.rd] = r;
            if (r >= NSTATES) trap(r);
            break;
          }
          case Op::ST: {
            const u8 ar = reg[in.ra], data = reg[in.rd];
            if (!valid(ar)) { trap(is_error_code(ar) ? ar : u8(ILLEGAL_ENC)); break; }
            const int addr = value(ar);
            if (addr < 0 || size_t(addr) >= tdm.size()) { trap(BUS_FAULT); break; }
            tdm.store(size_t(addr), data);
            break;
          }
          case Op::CALL: {
            if (sp == 0 || sp > tdm.size() || next > 121) { trap(STACK_FAULT); break; }
            tdm.store(--sp, from_int(int(next)));
            next = size_t(in.imm);
            break;
          }
          case Op::RET: {
            if (sp >= tdm.size()) { trap(STACK_FAULT); break; }
            const u8 ret = tdm.load(sp);
            if (!valid(ret) || value(ret) < 0) { trap(STACK_FAULT); break; }
            ++sp;
            next = size_t(value(ret));
            break;
          }
          case Op::SYS: trap(SYSCALL); break;
          case Op::BRK: trap(BREAKPOINT); break;
          case Op::HALT: halted = true; break;
          default: trap(ILLEGAL_INSTR);
        }
      }
      if (!halted) pc = next;  // precise exceptions: pc stays at faulting instr on halt
    }
  }
};

// =============================================================================
// PHASE 3 -- Translator: pseudo-C -> SSA IR -> optimizer -> register alloc
// =============================================================================
// Accepted source (straight-line, ';' or newline separated, // comments):
//     name = x                 name = x op y        op in + - * /
//     name = ~x                name = min(x,y)      name = max(x,y)
//     name = sti(x) | nti(x) | pti(x)
//     return a, b;             (optional: marks live-out values)
// Operands are variable names or integer literals in [-121,121].
// Every assignment creates a FRESH virtual register (this is the register
// renaming: WAR/WAW hazards vanish and dead stores become visible).
struct VInstr { Op op = Op::NOP; int dst = -1, a = -1, b = -1, imm = 0; };
struct CompileStats { int ir_before = 0, ir_after = 0, folded = 0, identity = 0, cse = 0, dead = 0; };
struct Compiled {
  std::vector<Instr> code;
  std::map<std::string, int> out_regs;  // returned name -> physical register
  CompileStats stats;
};

class Compiler {
 public:
  Compiled compile(const std::string& src, const std::vector<std::string>& inputs) {
    ir_.clear(); env_.clear(); returns_.clear(); nv_ = 0; ninputs_ = int(inputs.size());
    for (auto& n : inputs) env_[n] = nv_++;      // inputs occupy vregs 0..k-1
    parse(src);
    Compiled out;
    out.stats.ir_before = int(ir_.size());
    optimize(out.stats);
    out.stats.ir_after = int(ir_.size());
    allocate(out);
    return out;
  }

 private:
  std::vector<VInstr> ir_;
  std::map<std::string, int> env_;
  std::vector<std::string> returns_;
  int nv_ = 0, ninputs_ = 0;
  std::vector<int> repl_;  // vreg replacement map produced by the optimizer

  static std::string trim(std::string s) {
    size_t a = s.find_first_not_of(" \t\r"), b = s.find_last_not_of(" \t\r");
    return a == std::string::npos ? "" : s.substr(a, b - a + 1);
  }
  int emit(Op op, int a, int b, int imm = 0) {
    ir_.push_back({op, nv_, a, b, imm});
    return nv_++;
  }
  int operand(const std::string& tok) {
    if (tok.empty()) throw std::runtime_error("empty operand");
    bool lit = std::isdigit((unsigned char)tok[0]) ||
               (tok[0] == '-' && tok.size() > 1 && std::isdigit((unsigned char)tok[1]));
    if (lit) {
      int v = std::stoi(tok);
      if (v < -121 || v > 121) throw std::runtime_error("literal out of 5-trit range: " + tok);
      return emit(Op::LDI, -1, -1, v);
    }
    auto it = env_.find(tok);
    if (it == env_.end()) throw std::runtime_error("undefined variable: " + tok);
    return it->second;
  }
  void parse(std::string src) {
    for (char& c : src) if (c == ';') c = '\n';
    std::istringstream ss(src);
    std::string line;
    while (std::getline(ss, line)) {
      size_t c = line.find("//");
      if (c != std::string::npos) line.resize(c);
      line = trim(line);
      if (line.empty()) continue;
      if (line.rfind("return", 0) == 0) {
        std::istringstream rs(line.substr(6));
        std::string n;
        while (std::getline(rs, n, ',')) returns_.push_back(trim(n));
        continue;
      }
      size_t eq = line.find('=');
      if (eq == std::string::npos) throw std::runtime_error("syntax error: " + line);
      std::string lhs = trim(line.substr(0, eq)), rhs = trim(line.substr(eq + 1));
      env_[lhs] = rhs_value(rhs);
    }
  }
  int rhs_value(const std::string& r) {
    static const std::map<std::string, Op> fn = {{"min", Op::TMIN}, {"max", Op::TMAX},
                                                 {"sti", Op::STI}, {"nti", Op::NTI}, {"pti", Op::PTI}};
    size_t lp = r.find('(');
    if (lp != std::string::npos && r.back() == ')') {
      auto it = fn.find(trim(r.substr(0, lp)));
      if (it == fn.end()) throw std::runtime_error("unknown function in: " + r);
      std::string args = r.substr(lp + 1, r.size() - lp - 2);
      size_t cm = args.find(',');
      if (it->second == Op::TMIN || it->second == Op::TMAX) {
        if (cm == std::string::npos) throw std::runtime_error("need 2 args: " + r);
        int a = operand(trim(args.substr(0, cm)));
        int b = operand(trim(args.substr(cm + 1)));
        return emit(it->second, a, b);
      }
      return emit(it->second, operand(trim(args)), -1);
    }
    if (r[0] == '~') return emit(Op::STI, operand(trim(r.substr(1))), -1);
    size_t p = r.find_first_of("+-*/", 1);
    if (p == std::string::npos) return operand(r);  // plain copy / literal
    Op op = r[p] == '+' ? Op::ADD : r[p] == '-' ? Op::SUB : r[p] == '*' ? Op::MUL : Op::DIV;
    int a = operand(trim(r.substr(0, p)));
    int b = operand(trim(r.substr(p + 1)));
    return emit(op, a, b);
  }

  // ---- redundancy-checking pass: fold, simplify, CSE, then DCE ----------
  int R(int v) const { return v < 0 ? v : repl_[v]; }
  void optimize(CompileStats& st) {
    repl_.resize(nv_);
    std::iota(repl_.begin(), repl_.end(), 0);
    std::vector<std::optional<int>> cst(nv_);
    std::map<std::tuple<int, int, int, int>, int> seen;
    std::map<int, VInstr> def;
    std::vector<VInstr> out;
    const Tables& T = tables();

    for (VInstr in : ir_) {
      in.a = R(in.a); in.b = R(in.b);
      int bi = bin_index(in.op), ui = un_index(in.op);
      // 1. constant folding -- uses the SAME LUTs as the runtime, so folded
      //    results are bit-identical. Faulting folds are left for runtime.
      if (bi >= 0 && cst[in.a] && cst[in.b]) {
        u8 r = T.bin[bi][(from_int(*cst[in.a]) << 8) | from_int(*cst[in.b])];
        if (valid(r)) { in = {Op::LDI, in.dst, -1, -1, value(r)}; st.folded++; }
      } else if (ui >= 0 && cst[in.a]) {
        u8 r = T.un[ui][from_int(*cst[in.a])];
        in = {Op::LDI, in.dst, -1, -1, value(r)}; st.folded++;
      }
      if (in.op == Op::LDI) cst[in.dst] = in.imm;
      // 2. algebraic identities (never ones that could hide a fault: x*0 is kept)
      auto is = [&](int v, int k) { return cst[v] && *cst[v] == k; };
      int alias = -1;
      if (in.op == Op::ADD && is(in.b, 0)) alias = in.a;
      else if (in.op == Op::ADD && is(in.a, 0)) alias = in.b;
      else if (in.op == Op::SUB && is(in.b, 0)) alias = in.a;
      else if (in.op == Op::MUL && is(in.b, 1)) alias = in.a;
      else if (in.op == Op::MUL && is(in.a, 1)) alias = in.b;
      else if (in.op == Op::DIV && is(in.b, 1)) alias = in.a;
      else if (in.op == Op::STI && def.count(in.a) && def[in.a].op == Op::STI) alias = def[in.a].a;
      if (alias >= 0) { repl_[in.dst] = alias; st.identity++; continue; }
      // 3. common-subexpression elimination (commutative ops normalised)
      int ka = in.a, kb = in.b;
      if ((in.op == Op::ADD || in.op == Op::MUL || in.op == Op::TMIN || in.op == Op::TMAX) && ka > kb)
        std::swap(ka, kb);
      auto key = std::make_tuple(int(in.op), ka, kb, in.imm);
      auto it = seen.find(key);
      if (it != seen.end()) { repl_[in.dst] = it->second; st.cse++; continue; }
      seen[key] = in.dst;
      def[in.dst] = in;
      out.push_back(in);
    }
    // 4. dead-code elimination (backward liveness from the live-out set)
    std::vector<char> live(nv_, 0);
    if (returns_.empty()) for (auto& kv : env_) live[R(kv.second)] = 1;  // no return => all live
    else for (auto& n : returns_) {
      auto it = env_.find(n);
      if (it == env_.end()) throw std::runtime_error("return of undefined variable: " + n);
      live[R(it->second)] = 1;
    }
    std::vector<VInstr> keep;
    for (size_t i = out.size(); i-- > 0;) {
      if (!live[out[i].dst]) { st.dead++; continue; }
      if (out[i].a >= 0) live[out[i].a] = 1;
      if (out[i].b >= 0) live[out[i].b] = 1;
      keep.push_back(out[i]);
    }
    std::reverse(keep.begin(), keep.end());
    ir_ = keep;
  }

  // ---- linear-scan allocation of virtual regs onto the 9 physical ones ----
  void allocate(Compiled& out) {
    int n = int(ir_.size());
    std::vector<int> last(nv_, -1);
    for (int i = 0; i < n; i++) {
      if (ir_[i].a >= 0) last[ir_[i].a] = i;
      if (ir_[i].b >= 0) last[ir_[i].b] = i;
    }
    std::vector<std::string> outs;
    if (returns_.empty()) for (auto& kv : env_) outs.push_back(kv.first); else outs = returns_;
    for (auto& nme : outs) last[R(env_[nme])] = n;  // live-out vregs live to the end
    std::vector<int> preg(nv_, -1);
    bool used[NREGS] = {};
    if (ninputs_ > NREGS) throw std::runtime_error("too many inputs");
    for (int i = 0; i < ninputs_; i++) { preg[i] = i; used[i] = true; }
    for (int i = 0; i < ninputs_; i++) if (last[i] < 0) used[i] = false;  // unused input
    for (int i = 0; i < n; i++) {
      const VInstr& v = ir_[i];
      for (int s : {v.a, v.b})
        if (s >= 0 && last[s] == i && preg[s] >= 0) used[preg[s]] = false;  // freed after read
      int r = -1;
      for (int k = 0; k < NREGS; k++) if (!used[k]) { r = k; break; }
      if (r < 0) throw std::runtime_error("register pressure > 9 (spilling not implemented)");
      used[r] = true;
      preg[v.dst] = r;
      Instr ins;
      ins.op = v.op; ins.rd = u8(r); ins.imm = v.imm;
      ins.ra = v.a >= 0 ? u8(preg[v.a]) : 0;
      ins.rb = v.b >= 0 ? u8(preg[v.b]) : 0;
      out.code.push_back(ins);
    }
    out.code.push_back({Op::HALT, 0, 0, 0, 0});
    for (auto& nme : outs) out.out_regs[nme] = preg[R(env_[nme])];
  }
};

// =============================================================================
// PHASE 5 -- Packed storage, cache-line alignment, batch (SWAR / SIMD) layer
// =============================================================================
// DENSITY: the byte format already stores 5 trits in 8 bits = 1.600 bits/trit,
// within 0.95% of the information-theoretic limit log2(3) = 1.585. Bigger
// base-3 groupings (e.g. 53 trits in 84 bits) buy <1% and cost O(1) random
// access plus the in-band fault codes, so we keep the byte word. What this
// phase removes is everything AROUND the byte: no per-element padding, no
// pointer chasing, 64-byte-aligned storage, and whole-register batch ops.
//
//   TritVector  contiguous u8[] (1 word = 1 byte, index i -> byte i, no div)
//               aligned to 64 B; capacity rounded up to whole cache lines
//               (<= 63 B slack PER ARRAY, never per element); the slack is
//               kept at BIAS (= 0 trits) so a stray full-line load is harmless.
//   Kernels     scalar LUT (reference) | SWAR on u64 (8 words/register,
//               portable) | AVX2 (32 words/register, runtime-dispatched).
//   Faults      stay IN-BAND: a bulk op writes OVF_POS / NaR / ... into the
//               output byte exactly as the scalar ALU would, and returns the
//               number of faulted outputs. Fast paths only handle all-valid
//               chunks; any chunk holding a spare-state byte is re-run through
//               the LUT, so semantics are bit-identical to Phase 2 (tested).
using u64 = uint64_t;
constexpr size_t CACHE_LINE = 64;

// One cache line of packed storage: 64 words = 320 trits.
struct alignas(CACHE_LINE) TritLine { u8 w[CACHE_LINE]; };
static_assert(sizeof(TritLine) == CACHE_LINE && alignof(TritLine) == CACHE_LINE, "TritLine must be one cache line");
constexpr size_t TRITS_PER_LINE = CACHE_LINE * TRITS;

enum class Kernel { Auto, Scalar, Swar, Avx2 };

// ---------------------------------------------------------------------------
// SWAR: treat a u64 as 8 independent packed words. All routines are lane-wise,
// so they are endian-neutral. "valid" variants REQUIRE every lane <= 242.
// ---------------------------------------------------------------------------
namespace swar {
constexpr u64 ONES  = 0x0101010101010101ULL;
constexpr u64 HI8   = 0x8080808080808080ULL;
constexpr u64 LO7   = 0x7F7F7F7F7F7F7F7FULL;
constexpr u64 E16   = 0x00FF00FF00FF00FFULL;  // low byte of each 16-bit lane
constexpr u64 ONE16 = 0x0001000100010001ULL;
constexpr u64 HI16  = 0x8000800080008000ULL;

// memcpy compiles to a single (unaligned-safe) mov and avoids aliasing UB.
inline u64 load(const u8* p) { u64 x; std::memcpy(&x, p, 8); return x; }
inline void store(u8* p, u64 x) { std::memcpy(p, &x, 8); }

// 0x80 in every lane whose byte is a spare state (>= 243), else 0x00.
// byte >= 243  <=>  bit7 set AND (low7 >= 115)  <=>  bit7 && carry-out of low7+13.
inline u64 fault_mask(u64 x) { return x & (((x & LO7) + 13 * ONES) & HI8); }

// Counts faulted lanes WITHOUT popcnt (baseline x86-64 has none, so
// __builtin_popcountll becomes a libgcc call): each byte lane accumulates 0/1
// per word; flush before any lane can reach 256, then reduce lanes with one multiply.
struct FaultAcc {
  u64 acc = 0;
  unsigned pending = 0;
  size_t total = 0;
  void flush() {
    const u64 x = (acc & E16) + ((acc >> 8) & E16);  // four 16-bit lanes, each <= 510
    total += size_t((x * ONE16) >> 48);               // sum of the four lanes
    acc = 0;
    pending = 0;
  }
  void add_word(u64 r) {  // r = a word of OUTPUT bytes
    acc += fault_mask(r) >> 7;
    if (++pending == 255) flush();
  }
  size_t result() { flush(); return total; }
};

// STI / negate: raw' = 242 - raw. With every lane <= 242 no lane ever borrows.
inline u64 sti_valid(u64 x) { return 0xF2 * ONES - x; }

// Add two vectors of four 16-bit lanes holding raw words 0..242 each.
// t = rawA + rawB  (0..484);  result raw = t - 121, valid iff 121 <= t <= 363.
// The "+K" probes put the comparison result in bit 15 of the lane (no lane
// can carry into its neighbour: max 484 + 0x7F87 < 0x10000).
inline u64 add_lanes16(u64 a, u64 b) {
  const u64 t = a + b;
  const u64 ge121 = (t + 0x7F87 * ONE16) & HI16;  // t >= 121      (0x8000 - 121)
  const u64 ge364 = (t + 0x7E94 * ONE16) & HI16;  // t >= 364 => overflow (0x8000 - 364)
  const u64 lt121 = ge121 ^ HI16;                 // t <  121 => underflow
  const u64 ok = (ge121 ^ ge364) >> 15;           // 1 in-range lane -> bit 0 of lane
  const u64 res = ((t | HI16) - 121 * ONE16) & E16;  // |HI16 stops cross-lane borrow
  return (res & (ok * 0xFF)) | ((lt121 >> 15) * u64(OVF_NEG)) | ((ge364 >> 15) * u64(OVF_POS));
}
// 8 words per call: even bytes and odd bytes go through separate 16-bit lanes.
inline u64 add_valid(u64 a, u64 b) {
  return add_lanes16(a & E16, b & E16) | (add_lanes16((a >> 8) & E16, (b >> 8) & E16) << 8);
}
inline u64 sub_valid(u64 a, u64 b) { return add_valid(a, sti_valid(b)); }  // a - b == a + (-b)

// Table-driven batches for ops with no arithmetic shortcut (NTI/PTI/TMIN/TMAX/MUL/DIV...).
inline u64 lut8(u64 x, const u8* t) {
  u64 r = 0;
  for (int k = 0; k < 64; k += 8) r |= u64(t[(x >> k) & 0xFF]) << k;
  return r;
}
inline u64 lut8_bin(u64 a, u64 b, const u8* t) {
  u64 r = 0;
  for (int k = 0; k < 64; k += 8) r |= u64(t[(((a >> k) & 0xFF) << 8) | ((b >> k) & 0xFF)]) << k;
  return r;
}
}  // namespace swar

// ---------------------------------------------------------------------------
// Bulk kernels. Every kernel: any n, any alignment, o may alias a or b
// element-for-element, returns the number of FAULTED OUTPUT words.
// ---------------------------------------------------------------------------
namespace kern {
inline bool have_avx2() {
#if BCT_X86
  static const bool v = __builtin_cpu_supports("avx2");
  return v;
#else
  return false;
#endif
}

// Reference: exact Phase-2 LUT semantics for ANY input byte.
inline size_t addsub_scalar(const u8* a, const u8* b, u8* o, size_t n, bool sub) {
  const u8* T = tables().bin[sub ? B_SUB : B_ADD];
  size_t f = 0;
  for (size_t i = 0; i < n; i++) {
    const u8 r = T[(a[i] << 8) | b[i]];
    o[i] = r;
    f += r >= NSTATES;
  }
  return f;
}

template <bool SUB>
inline size_t addsub_swar(const u8* a, const u8* b, u8* o, size_t n) {
  size_t i = 0, f = 0;
  swar::FaultAcc acc;
  for (; i + 8 <= n; i += 8) {
    const u64 x = swar::load(a + i), y = swar::load(b + i);
    if (swar::fault_mask(x) | swar::fault_mask(y)) {  // rare: spare-state input -> exact LUT semantics
      f += addsub_scalar(a + i, b + i, o + i, 8, SUB);
      continue;
    }
    const u64 r = SUB ? swar::sub_valid(x, y) : swar::add_valid(x, y);
    swar::store(o + i, r);
    acc.add_word(r);
  }
  return f + acc.result() + addsub_scalar(a + i, b + i, o + i, n - i, SUB);
}

#if BCT_X86
// AVX2: 32 words per instruction. raw -> int8 value is a plain subtract of 121
// (values -121..121 fit int8), then a SATURATING int8 add/sub: any |sum| > 121
// is detectable after saturation because 121 < 127.
template <bool SUB>
__attribute__((target("avx2,popcnt"))) inline size_t addsub_avx2(const u8* a, const u8* b, u8* o, size_t n) {
  const __m256i k242 = _mm256_set1_epi8(char(242)), k121 = _mm256_set1_epi8(121),
                km121 = _mm256_set1_epi8(-121), kpos = _mm256_set1_epi8(char(OVF_POS)),
                kneg = _mm256_set1_epi8(char(OVF_NEG));
  size_t i = 0, f = 0;
  for (; i + 32 <= n; i += 32) {
    const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
    const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
    const __m256i bad = _mm256_or_si256(_mm256_subs_epu8(va, k242), _mm256_subs_epu8(vb, k242));
    if (!_mm256_testz_si256(bad, bad)) {  // some byte > 242
      f += addsub_scalar(a + i, b + i, o + i, 32, SUB);
      continue;
    }
    const __m256i sa = _mm256_sub_epi8(va, k121), sb = _mm256_sub_epi8(vb, k121);
    const __m256i s = SUB ? _mm256_subs_epi8(sa, sb) : _mm256_adds_epi8(sa, sb);
    const __m256i over = _mm256_cmpgt_epi8(s, k121), under = _mm256_cmpgt_epi8(km121, s);
    __m256i r = _mm256_add_epi8(s, k121);  // back to raw (valid lanes)
    r = _mm256_blendv_epi8(r, kpos, over);
    r = _mm256_blendv_epi8(r, kneg, under);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(o + i), r);
    f += size_t(__builtin_popcount(unsigned(_mm256_movemask_epi8(_mm256_or_si256(over, under)))));
  }
  return f + addsub_swar<SUB>(a + i, b + i, o + i, n - i);
}
__attribute__((target("avx2,popcnt"))) inline size_t fault_count_avx2(const u8* p, size_t n) {
  const __m256i k242 = _mm256_set1_epi8(char(242)), z = _mm256_setzero_si256();
  size_t i = 0, f = 0;
  for (; i + 32 <= n; i += 32) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i));
    const unsigned okmask = unsigned(_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_subs_epu8(v, k242), z)));
    f += size_t(32 - __builtin_popcount(okmask));
  }
  for (; i < n; i++) f += p[i] >= NSTATES;
  return f;
}
#endif

inline size_t addsub(const u8* a, const u8* b, u8* o, size_t n, bool sub, Kernel k) {
  if (k == Kernel::Auto) k = have_avx2() ? Kernel::Avx2 : Kernel::Swar;
  if (k == Kernel::Avx2 && !have_avx2()) k = Kernel::Swar;
#if BCT_X86
  if (k == Kernel::Avx2) return sub ? addsub_avx2<true>(a, b, o, n) : addsub_avx2<false>(a, b, o, n);
#endif
  if (k == Kernel::Swar) return sub ? addsub_swar<true>(a, b, o, n) : addsub_swar<false>(a, b, o, n);
  return addsub_scalar(a, b, o, n, sub);
}

inline size_t fault_count(const u8* p, size_t n, Kernel k) {
  if (k == Kernel::Auto) k = have_avx2() ? Kernel::Avx2 : Kernel::Swar;
  if (k == Kernel::Avx2 && !have_avx2()) k = Kernel::Swar;
#if BCT_X86
  if (k == Kernel::Avx2) return fault_count_avx2(p, n);
#endif
  size_t i = 0, f = 0;
  if (k == Kernel::Swar) {
    swar::FaultAcc acc;
    for (; i + 8 <= n; i += 8) acc.add_word(swar::load(p + i));
    f = acc.result();
  }
  for (; i < n; i++) f += p[i] >= NSTATES;
  return f;
}

// STI (negate): one subtract per 8 words when valid, LUT otherwise.
inline size_t neg_swar(const u8* a, u8* o, size_t n) {
  const u8* T = tables().un[U_STI];
  size_t i = 0, f = 0;
  swar::FaultAcc acc;
  for (; i + 8 <= n; i += 8) {
    const u64 x = swar::load(a + i);
    const u64 r = swar::fault_mask(x) ? swar::lut8(x, T) : swar::sti_valid(x);
    swar::store(o + i, r);
    acc.add_word(r);
  }
  f = acc.result();
  for (; i < n; i++) { o[i] = T[a[i]]; f += o[i] >= NSTATES; }
  return f;
}
// Any unary gate with a 256-entry table (NTI / PTI / ...): table is 256 B, L1-resident.
inline size_t unary_lut(const u8* a, u8* o, size_t n, const u8* t) {
  size_t i = 0, f = 0;
  swar::FaultAcc acc;
  for (; i + 8 <= n; i += 8) {
    const u64 r = swar::lut8(swar::load(a + i), t);
    swar::store(o + i, r);
    acc.add_word(r);
  }
  f = acc.result();
  for (; i < n; i++) { o[i] = t[a[i]]; f += o[i] >= NSTATES; }
  return f;
}
// Any binary op via its 64 KB table (TMIN / TMAX / MUL / DIV): digit-wise ops
// have no arithmetic shortcut in positional packing, so we batch the lookups.
inline size_t binary_lut(const u8* a, const u8* b, u8* o, size_t n, const u8* t) {
  size_t i = 0, f = 0;
  swar::FaultAcc acc;
  for (; i + 8 <= n; i += 8) {
    const u64 r = swar::lut8_bin(swar::load(a + i), swar::load(b + i), t);
    swar::store(o + i, r);
    acc.add_word(r);
  }
  f = acc.result();
  for (; i < n; i++) { o[i] = t[(a[i] << 8) | b[i]]; f += o[i] >= NSTATES; }
  return f;
}
}  // namespace kern

// ---------------------------------------------------------------------------
// TritVector: contiguous, 64-byte-aligned array of packed 5-trit words.
// ---------------------------------------------------------------------------
class TritVector {
 public:
  static constexpr int TRIT_FAULT = 2;  // get_trit() result for a word in a spare state

  TritVector() = default;
  explicit TritVector(size_t n, u8 fill = BIAS) { resize(n, fill); }
  TritVector(const TritVector& o) {
    reserve(o.n_);
    if (o.n_) std::memcpy(p_, o.p_, o.n_);
    n_ = o.n_;
  }
  TritVector(TritVector&& o) noexcept : p_(o.p_), n_(o.n_), cap_(o.cap_) { o.p_ = nullptr; o.n_ = o.cap_ = 0; }
  TritVector& operator=(TritVector o) noexcept { swap(o); return *this; }  // copy-and-swap (copy + move)
  ~TritVector() { release(p_); }
  void swap(TritVector& o) noexcept { std::swap(p_, o.p_); std::swap(n_, o.n_); std::swap(cap_, o.cap_); }

  // ---- size / memory ----
  size_t size() const { return n_; }                  // words
  size_t size_trits() const { return n_ * TRITS; }    // trits
  bool empty() const { return n_ == 0; }
  size_t capacity() const { return cap_; }            // words (== bytes), multiple of 64
  size_t footprint() const { return cap_; }           // bytes actually allocated
  u8* data() { return p_; }
  const u8* data() const { return p_; }

  void reserve(size_t want) {
    if (want <= cap_) return;
    const size_t cap = round_up(want);
    u8* q = static_cast<u8*>(::operator new(cap, std::align_val_t(CACHE_LINE)));
    if (n_) std::memcpy(q, p_, n_);
    std::memset(q + n_, BIAS, cap - n_);  // slack = valid zero words
    release(p_);
    p_ = q;
    cap_ = cap;
  }
  void resize(size_t n, u8 fill = BIAS) {
    reserve(n);
    if (n > n_) std::memset(p_ + n_, fill, n - n_);
    else if (n < n_) std::memset(p_ + n, BIAS, n_ - n);  // keep slack at BIAS
    n_ = n;
  }
  void clear() { resize(0); }
  void push_back(u8 raw) {
    if (n_ == cap_) reserve(cap_ ? cap_ * 2 : CACHE_LINE);
    p_[n_++] = raw;
  }
  void push_value(int v) { push_back(from_int(v)); }  // out-of-range -> OVF code, like the ALU

  // ---- word access (index i -> byte i) ----
  u8 get(size_t i) const { return p_[i]; }
  void set(size_t i, u8 raw) { p_[i] = raw; }
  u8 operator[](size_t i) const { return p_[i]; }
  u8 at(size_t i) const {
    if (i >= n_) throw std::out_of_range("TritVector::at");
    return p_[i];
  }
  std::optional<int> get_value(size_t i) const {  // nullopt for a spare-state word
    const u8 r = p_[i];
    if (!valid(r)) return std::nullopt;
    return bct::value(r);
  }
  void set_value(size_t i, int v) { p_[i] = from_int(v); }
  Trit5 word(size_t i) const { return Trit5{p_[i]}; }
  void set_word(size_t i, Trit5 w) { p_[i] = w.raw; }

  // ---- trit access: trit t lives in word t/5 at digit t%5 (digit 0 = 3^0).
  // raw = sum (t_i + 1) * 3^i, so changing digit i by d changes raw by d * 3^i.
  int get_trit(size_t t) const {
    const u8 r = p_[t / TRITS];
    if (!valid(r)) return TRIT_FAULT;
    return int((r / P3[t % TRITS]) % 3) - 1;
  }
  bool set_trit(size_t t, int v) {  // refuses to touch a faulted word (faults are sticky)
    u8& r = p_[t / TRITS];
    if (!valid(r) || v < -1 || v > 1) return false;
    const int pos = int(t % TRITS), cur = int((r / P3[pos]) % 3);
    r = u8(int(r) + (v + 1 - cur) * P3[pos]);
    return true;
  }

  // ---- fault inspection ----
  size_t fault_count(Kernel k = Kernel::Auto) const { return kern::fault_count(p_, n_, k); }
  size_t first_fault() const {  // index of first spare-state word, or size() if none
    size_t i = 0;
    for (; i + 8 <= n_; i += 8)
      if (swar::fault_mask(swar::load(p_ + i))) break;
    for (; i < n_; i++)
      if (p_[i] >= NSTATES) return i;
    return n_;
  }
  // Feed every faulted word to the CPU's trap machinery (pc = element index,
  // so the Cpu log records WHERE it happened). Stops early if a handler halts.
  size_t raise_faults(Cpu& cpu, size_t max_traps = SIZE_MAX) const {
    const size_t saved_pc = cpu.pc;
    size_t k = 0, i = 0;
    while (i < n_ && k < max_traps) {
      if (i + 8 <= n_ && !swar::fault_mask(swar::load(p_ + i))) { i += 8; continue; }  // skip clean 8-word groups
      if (p_[i] >= NSTATES) {
        cpu.pc = i;
        cpu.trap(p_[i]);
        k++;
        if (cpu.halted) break;
      }
      i++;
    }
    cpu.pc = saved_pc;
    return k;
  }

 private:
  static constexpr int P3[TRITS] = {1, 3, 9, 27, 81};
  static size_t round_up(size_t n) { return (n + CACHE_LINE - 1) & ~(CACHE_LINE - 1); }
  static void release(u8* p) { if (p) ::operator delete(p, std::align_val_t(CACHE_LINE)); }
  u8* p_ = nullptr;
  size_t n_ = 0, cap_ = 0;
};

// ---- bulk ops on TritVectors. Return the number of faulted output words. ----
// `out` may alias an input (in-place). Sizes must match.
inline void require_same_size(const TritVector& a, const TritVector& b) {
  if (a.size() != b.size()) throw std::invalid_argument("TritVector size mismatch");
}
inline size_t vec_add(const TritVector& a, const TritVector& b, TritVector& out, Kernel k = Kernel::Auto) {
  require_same_size(a, b);
  out.resize(a.size());
  return kern::addsub(a.data(), b.data(), out.data(), a.size(), false, k);
}
inline size_t vec_sub(const TritVector& a, const TritVector& b, TritVector& out, Kernel k = Kernel::Auto) {
  require_same_size(a, b);
  out.resize(a.size());
  return kern::addsub(a.data(), b.data(), out.data(), a.size(), true, k);
}
inline size_t vec_unary(UnIdx op, const TritVector& a, TritVector& out) {
  out.resize(a.size());
  if (op == U_STI) return kern::neg_swar(a.data(), out.data(), a.size());
  return kern::unary_lut(a.data(), out.data(), a.size(), tables().un[op]);
}
inline size_t vec_binary(BinIdx op, const TritVector& a, const TritVector& b, TritVector& out, Kernel k = Kernel::Auto) {
  if (op == B_ADD) return vec_add(a, b, out, k);
  if (op == B_SUB) return vec_sub(a, b, out, k);
  require_same_size(a, b);
  out.resize(a.size());
  return kern::binary_lut(a.data(), b.data(), out.data(), a.size(), tables().bin[op]);
}
}  // namespace bct

// =============================================================================
// PHASE 4 -- Test suite, fault injection, benchmarks
// =============================================================================
using namespace bct;
static int g_fail = 0, g_pass = 0;
#define CHECK(cond)                                                          \
  do {                                                                       \
    if (cond) g_pass++;                                                      \
    else { g_fail++; printf("  FAIL line %d: %s\n", __LINE__, #cond); }      \
  } while (0)

template <class T> static inline void escape(T& v) {
#if defined(__GNUC__)
  asm volatile("" : "+r"(v));
#else
  volatile T s = v; v = s;
#endif
}

static void phase1_report(bool full) {
  printf("=== PHASE 1: state mapping (raw = value + 121) ===\n");
  printf("  value  trits(t4..t0)  raw  hex   binary\n");
  auto row = [&](int v) {
    u8 b = from_int(v);
    printf("  %+4d   %s        %3d  0x%02X  %s\n", v, trit_str(b).c_str(), b, b, bin_str(b).c_str());
  };
  if (full) for (int v = -121; v <= 121; v++) row(v);
  else for (int v : {-121, -120, -13, -1, 0, 1, 2, 13, 120, 121}) row(v);
  printf("  ... (use --table for all 243 rows)\n  spare states:\n");
  for (int b = NaR; b <= HALT_TRAP; b++)
    printf("  ----   (spare)       %3d  0x%02X  %s  %s\n", b, b, bin_str(u8(b)).c_str(), code_name(u8(b)));
  // exhaustive round-trip
  for (int v = -121; v <= 121; v++) {
    u8 b = from_int(v);
    Trits t = to_trits(b);
    CHECK(from_trits(t) == b);
    CHECK(value(b) == v);
    for (auto x : t) CHECK(x >= -1 && x <= 1);
  }
}

static void test_alu() {
  printf("\n=== PHASE 2: ALU / gate verification ===\n");
  const Tables& T = tables();
  // Exhaustive arithmetic vs. integer reference (all 243x243 pairs).
  for (int a = -121; a <= 121; a++)
    for (int b = -121; b <= 121; b++) {
      u8 ra = from_int(a), rb = from_int(b);
      auto ref = [&](int v) { return from_int(v); };
      CHECK(T.bin[B_ADD][(ra << 8) | rb] == ref(a + b));
      CHECK(T.bin[B_SUB][(ra << 8) | rb] == ref(a - b));
      CHECK(T.bin[B_MUL][(ra << 8) | rb] == ref(a * b));
      CHECK(T.bin[B_DIV][(ra << 8) | rb] == (b == 0 ? u8(DIV_ZERO) : ref(a / b)));
      // De Morgan in balanced ternary: STI(TMIN(a,b)) == TMAX(STI a, STI b)
      u8 lhs = T.un[U_STI][T.bin[B_TMIN][(ra << 8) | rb]];
      u8 rhs = T.bin[B_TMAX][(T.un[U_STI][ra] << 8) | T.un[U_STI][rb]];
      CHECK(lhs == rhs);
    }
  // Unary gate truth tables on a single trit  (-1, 0, +1)
  struct { int in, sti, nti, pti; } tt[] = {{-1, 1, 1, 1}, {0, 0, -1, 1}, {1, -1, -1, -1}};
  printf("  trit  STI  NTI  PTI\n");
  for (auto& r : tt) {
    printf("   %+d   %+d   %+d   %+d\n", r.in, r.sti, r.nti, r.pti);
    CHECK(g_sti(r.in) == r.sti); CHECK(g_nti(r.in) == r.nti); CHECK(g_pti(r.in) == r.pti);
  }
  // Word-level: STI is integer negation; TMIN/TMAX are trit-wise
  CHECK(sti(Trit5::of(42)).value() == -42);
  CHECK(tmin(Trit5::of(1), Trit5::of(3)).value() == 0);  // 1=(0000+) 3=(000+0): trit-wise min = 0, NOT integer min (1)
  CHECK(tmax(Trit5::of(1), Trit5::of(3)).value() == 4);  // trit-wise max = (000++) = 4, NOT integer max (3)
  printf("  exhaustive 243x243 add/sub/mul/div + De Morgan checked (%d pass, %d fail)\n", g_pass, g_fail);
}

static void test_faults() {
  printf("\n=== PHASE 4a: fault-state tests ===\n");
  auto prog = [](std::initializer_list<Instr> l) { std::vector<Instr> v(l); v.push_back({Op::HALT}); return v; };
  auto I = [](Op op, int rd, int ra, int rb, int imm = 0) { return Instr{op, u8(rd), u8(ra), u8(rb), imm}; };
  {  // positive overflow
    Cpu c;
    c.run(prog({I(Op::LDI, 0, 0, 0, 121), I(Op::LDI, 1, 0, 0, 1), I(Op::ADD, 2, 0, 1)}));
    printf("  121 + 1      -> %s, flags=%s, trap pc=%zu\n", code_name(c.reg[2]), code_name(c.flags), c.log[0].pc);
    CHECK(c.reg[2] == OVF_POS && c.flags == CARRY_POS && c.log.size() == 1 && c.log[0].pc == 2);
  }
  {  // underflow
    Cpu c;
    c.run(prog({I(Op::LDI, 0, 0, 0, -121), I(Op::LDI, 1, 0, 0, -1), I(Op::ADD, 2, 0, 1)}));
    printf("  -121 + -1    -> %s, flags=%s\n", code_name(c.reg[2]), code_name(c.flags));
    CHECK(c.reg[2] == OVF_NEG && c.flags == CARRY_NEG);
  }
  {  // multiply overflow + sticky propagation (NaN-like)
    Cpu c;
    c.run(prog({I(Op::LDI, 0, 0, 0, 12), I(Op::LDI, 1, 0, 0, 11), I(Op::MUL, 2, 0, 1),
                I(Op::ADD, 3, 2, 0), I(Op::SUB, 4, 3, 1)}));
    printf("  12*11, then +12, -11 -> %s %s %s (sticky)\n", code_name(c.reg[2]), code_name(c.reg[3]), code_name(c.reg[4]));
    CHECK(c.reg[2] == OVF_POS && c.reg[3] == OVF_POS && c.reg[4] == OVF_POS);
  }
  {  // divide by zero
    Cpu c;
    c.run(prog({I(Op::LDI, 0, 0, 0, 5), I(Op::LDI, 1, 0, 0, 0), I(Op::DIV, 2, 0, 1)}));
    printf("  5 / 0        -> %s\n", code_name(c.reg[2]));
    CHECK(c.reg[2] == DIV_ZERO);
  }
  {  // NaR injection and propagation through gates and arithmetic
    Cpu c;
    c.reg[0] = NaR; c.reg[1] = from_int(7);
    c.run(prog({I(Op::ADD, 2, 0, 1), I(Op::MUL, 3, 2, 1), I(Op::STI, 4, 3, 0)}));
    printf("  NaR+7 -> %s, *7 -> %s, STI -> %s\n", code_name(c.reg[2]), code_name(c.reg[3]), code_name(c.reg[4]));
    CHECK(c.reg[2] == NaR && c.reg[3] == NaR && c.reg[4] == NaR);
  }
  {  // flag code used as data -> ILLEGAL_ENC, machine halts precisely
    Cpu c;
    c.reg[0] = CARRY_POS; c.reg[1] = from_int(1);
    c.run(prog({I(Op::NOP, 0, 0, 0), I(Op::ADD, 2, 0, 1), I(Op::LDI, 3, 0, 0, 9)}));
    printf("  CARRY_POS + 1 -> %s, halted at pc=%zu, r3 untouched=%d\n", code_name(c.reg[2]), c.pc, c.reg[3] == BIAS);
    CHECK(c.reg[2] == ILLEGAL_ENC && c.halted && c.pc == 1 && c.reg[3] == BIAS);
  }
  {  // bad opcode / bus fault
    Cpu c;
    c.run({Instr{Op(200), 0, 0, 0, 0}});
    CHECK(c.log.size() == 1 && c.log[0].code == ILLEGAL_INSTR && c.halted);
    Cpu d;
    d.run({I(Op::JMP, 0, 0, 0, 99)});
    CHECK(d.trap_count[BUS_FAULT - NaR] == 1 && d.halted);
    printf("  bad opcode -> ILLEGAL_INSTR, JMP @99 -> BUS_FAULT: OK\n");
  }
  {  // SYS / BRK traps with a custom handler; counting loop with strict overflow trap
    Cpu c;
    static int sys_hits = 0;
    c.set_handler(SYSCALL, [](Cpu&, u8, size_t) { sys_hits++; return TrapAction::Resume; });
    c.run(prog({I(Op::SYS, 0, 0, 0), I(Op::SYS, 0, 0, 0), I(Op::BRK, 0, 0, 0)}));
    CHECK(sys_hits == 2 && c.trap_count[BREAKPOINT - NaR] == 1);
  }
  {  // loop: acc += n; n -= 1;  with n=16 the sum exceeds 121 -> precise OVF trap
    std::vector<Instr> p = {I(Op::LDI, 0, 0, 0, 0), I(Op::LDI, 1, 0, 0, 16), I(Op::LDI, 2, 0, 0, -1),
                            I(Op::BEQZ, 0, 1, 0, 7), I(Op::ADD, 0, 0, 1), I(Op::ADD, 1, 1, 2),
                            I(Op::JMP, 0, 0, 0, 3), I(Op::HALT, 0, 0, 0)};
    Cpu c;
    c.set_handler(OVF_POS, [](Cpu&, u8, size_t) { return TrapAction::Halt; });
    c.run(p);
    printf("  sum 16+15+... halts at pc=%zu with n=%d (sum before fault=121+5)\n", c.pc, value(c.reg[1]));
    CHECK(c.halted && c.pc == 4 && c.reg[0] == OVF_POS && value(c.reg[1]) == 5);
    Cpu ok;  // n=15 -> 120, no fault
    p[1].imm = 15;
    ok.run(p);
    CHECK(ok.log.empty() && value(ok.reg[0]) == 120);
  }
  printf("  fault tests done (%d pass, %d fail)\n", g_pass, g_fail);
}

static const char* kKernel = R"(
  t1 = x * y
  t2 = t1 + x
  t3 = t2 - y
  t4 = x * y          // redundant: CSE removes it
  t5 = t3 + t4
  k  = 0
  t5z = t5 + k        // identity: removed
  dead = t5 * t5      // never returned: DCE removes it
  n  = ~t5z
  z  = n + 3
  return z;
)";

static void demo_compiler() {
  printf("\n=== PHASE 3: translator demo ===\n  source: z = -((x*y + x - y) + x*y) + 3\n");
  Compiler comp;
  Compiled c = comp.compile(kKernel, {"x", "y"});
  printf("  IR %d -> %d  (folded=%d identity=%d cse=%d dead=%d)\n", c.stats.ir_before, c.stats.ir_after,
         c.stats.folded, c.stats.identity, c.stats.cse, c.stats.dead);
  for (size_t i = 0; i < c.code.size(); i++) printf("    %2zu: %s\n", i, disasm(c.code[i]).c_str());
  printf("  inputs: x->r0, y->r1; output z->r%d\n", c.out_regs["z"]);
  int bad = 0;
  for (int x = -5; x <= 5; x++)
    for (int y = -5; y <= 5; y++) {
      Cpu cpu; cpu.reg[0] = from_int(x); cpu.reg[1] = from_int(y);
      cpu.run(c.code);
      bad += value(cpu.reg[c.out_regs["z"]]) != -((x * y + x - y) + x * y) + 3;
    }
  CHECK(bad == 0);
  // Constant folding + overflow left to runtime
  Compiled f = comp.compile("a = 5; b = a * 3; c = b + 100; d = c + 100; return d;", {});
  printf("  const-fold demo: %zu instrs; folded=%d (5*3 and +100 fold at compile time; the 2nd +100 would overflow, so it is left to fault at runtime)\n",
         f.code.size(), f.stats.folded);
  Cpu cpu; cpu.run(f.code);
  CHECK(cpu.reg[f.out_regs["d"]] == OVF_POS);
}

template <class F> static double ns_per(uint64_t iters, F&& f) {
  f(iters / 10 + 1);  // warm-up
  auto t0 = std::chrono::steady_clock::now();
  f(iters);
  auto t1 = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::nano>(t1 - t0).count() / double(iters);
}

static void benchmark() {
  printf("\n=== PHASE 4b: benchmarks (build with -O2; numbers are machine-specific) ===\n");
  const Tables& T = tables();
  // (1) raw ADD throughput: LUT add on biased bytes vs. native int8 add
  const uint64_t N1 = 100000000ULL;
  u8 one = from_int(1), mone = from_int(-1);
  double t_lut = ns_per(N1, [&](uint64_t n) {
    u8 acc = BIAS;
    for (uint64_t i = 0; i < n; i++) {
      u8 k = (i & 1) ? one : mone;
      acc = T.bin[B_ADD][(acc << 8) | k];
      escape(acc);
    }
    escape(acc);
  });
  double t_nat = ns_per(N1, [&](uint64_t n) {
    int8_t acc = 0;
    for (uint64_t i = 0; i < n; i++) { acc = int8_t(acc + ((i & 1) ? 1 : -1)); escape(acc); }
    escape(acc);
  });
  double t_chk = ns_per(N1, [&](uint64_t n) {
    int acc = 0; int fault = 0;
    for (uint64_t i = 0; i < n; i++) {
      acc += (i & 1) ? 1 : -1;
      if (acc > 121 || acc < -121) fault = 1;  // native range check (same semantics)
      escape(acc);
    }
    escape(acc); escape(fault);
  });
  printf("  ADD chain   : ternary LUT %.2f ns | native int8 %.2f ns | native +range-check %.2f ns\n",
         t_lut, t_nat, t_chk);
  printf("                slowdown vs native: %.1fx, vs range-checked native: %.1fx\n", t_lut / t_nat, t_lut / t_chk);

  // (2) compiled kernel on the emulated CPU vs. native C++
  Compiler comp;
  Compiled c = comp.compile(kKernel, {"x", "y"});
  const int zr = c.out_regs["z"];
  const uint64_t N2 = 3000000ULL;
  Cpu cpu;
  uint64_t sink = 0;
  double t_emu = ns_per(N2, [&](uint64_t n) {
    for (uint64_t i = 0; i < n; i++) {
      cpu.reg[0] = from_int(int(i % 11) - 5);
      cpu.reg[1] = from_int(int((i * 7) % 11) - 5);
      cpu.run(c.code);
      sink += cpu.reg[zr];
    }
  });
  double t_nk = ns_per(N2, [&](uint64_t n) {
    for (uint64_t i = 0; i < n; i++) {
      int x = int(i % 11) - 5, y = int((i * 7) % 11) - 5;
      escape(x); escape(y);
      int t1 = x * y, t2 = t1 + x, t3 = t2 - y, t5 = t3 + t1, z = -t5 + 3;
      escape(z);
      sink += uint64_t(z);
    }
  });
  double t_nc = ns_per(N2, [&](uint64_t n) {
    for (uint64_t i = 0; i < n; i++) {
      int x = int(i % 11) - 5, y = int((i * 7) % 11) - 5;
      escape(x); escape(y);
      int f = 0;
      auto chk = [&](int v) { f |= (v > 121 || v < -121); return v; };
      int t1 = chk(x * y), t2 = chk(t1 + x), t3 = chk(t2 - y), t5 = chk(t3 + t1), z = chk(-t5 + 3);
      escape(z); escape(f);
      sink += uint64_t(z + f);
    }
  });
  double per_iter = double(cpu.retired) / double(N2 + N2 / 10 + 1);
  printf("  kernel      : emulated %.1f ns/iter (%.1f emulated instr/iter => %.2f ns/instr)\n", t_emu, per_iter,
         t_emu / per_iter);
  printf("                native %.2f ns/iter | native range-checked %.2f ns/iter\n", t_nk, t_nc);
  printf("                slowdown: %.1fx vs native, %.1fx vs range-checked native  (sink=%llu)\n", t_emu / t_nk,
         t_emu / t_nc, (unsigned long long)sink);
}


// =============================================================================
// PHASE 5 tests + benchmarks (packed storage / batch layer)
// =============================================================================
static uint64_t g_rng = 0x9E3779B97F4A7C15ULL;
static inline uint64_t rnd() {  // xorshift64*
  g_rng ^= g_rng >> 12; g_rng ^= g_rng << 25; g_rng ^= g_rng >> 27;
  return g_rng * 0x2545F4914F6CDD1DULL;
}
static inline u8 rnd_valid() { return u8(rnd() % NSTATES); }
static inline u8 rnd_spare() { return u8(NSTATES + rnd() % 13); }
// fault_permille: chance (per mille) that a byte is a spare state
static void fill_random(TritVector& v, unsigned fault_permille) {
  for (size_t i = 0; i < v.size(); i++) v.set(i, rnd() % 1000 < fault_permille ? rnd_spare() : rnd_valid());
}
static const char* kernel_name(Kernel k) {
  return k == Kernel::Scalar ? "scalar-LUT" : k == Kernel::Swar ? "SWAR-64" : k == Kernel::Avx2 ? "AVX2" : "auto";
}
static std::vector<Kernel> kernels_available() {
  std::vector<Kernel> k = {Kernel::Scalar, Kernel::Swar, Kernel::Auto};
  if (kern::have_avx2()) k.push_back(Kernel::Avx2);
  return k;
}

static void test_packed_storage() {
  printf("\n=== PHASE 5a: packed storage ===\n");
  CHECK(sizeof(TritLine) == 64 && alignof(TritLine) == 64);
  printf("  TritLine = %zu B = %zu words = %zu trits (one cache line)\n", sizeof(TritLine), CACHE_LINE, TRITS_PER_LINE);

  // alignment + growth + slack invariant on every push_back
  TritVector v;
  bool aligned = true, slack_ok = true, data_ok = true;
  for (int i = 0; i < 5000; i++) {
    v.push_value(i % 243 - 121);
    aligned &= (reinterpret_cast<uintptr_t>(v.data()) % 64) == 0;
    aligned &= (v.capacity() % 64) == 0;
  }
  for (size_t j = v.size(); j < v.capacity(); j++) slack_ok &= v.data()[j] == BIAS;
  for (int i = 0; i < 5000; i++) data_ok &= v.get(size_t(i)) == from_int(i % 243 - 121);
  CHECK(aligned); CHECK(slack_ok); CHECK(data_ok);
  TritVector exact(6400);  // exactly 100 cache lines: zero slack
  CHECK(exact.capacity() == 6400 && exact.footprint() == exact.size());
  TritVector odd(6401);
  CHECK(odd.capacity() == 6464 && odd.capacity() - odd.size() <= 63);
  // shrink keeps slack at BIAS; copy/move/assign
  odd.set(6400, 7);
  odd.resize(6000);
  bool shrink_ok = true;
  for (size_t j = 6000; j < odd.capacity(); j++) shrink_ok &= odd.data()[j] == BIAS;
  CHECK(shrink_ok);
  TritVector c = v, m = std::move(c), asg;
  asg = m;
  CHECK(c.size() == 0 && m.size() == v.size() && asg.size() == v.size());
  CHECK(std::memcmp(asg.data(), v.data(), v.size()) == 0);
  CHECK((reinterpret_cast<uintptr_t>(asg.data()) % 64) == 0);
  bool threw = false;
  try { v.at(v.size()); } catch (const std::out_of_range&) { threw = true; }
  CHECK(threw);

  // word get/set/value round trip over all 256 raw states
  TritVector w(256);
  for (int r = 0; r < 256; r++) w.set(size_t(r), u8(r));
  bool word_ok = true;
  for (int r = 0; r < 256; r++) {
    auto val = w.get_value(size_t(r));
    word_ok &= (r < NSTATES) ? (val && *val == r - BIAS && w.word(size_t(r)).value() == r - BIAS) : !val;
  }
  CHECK(word_ok);
  w.set_value(0, 122); w.set_value(1, -122); w.set_value(2, 121); w.set_value(3, -121);
  CHECK(w.get(0) == OVF_POS && w.get(1) == OVF_NEG && w.get(2) == 242 && w.get(3) == 0);

  // trit addressing: exhaustive over every valid word, digit and replacement value
  bool trit_ok = true;
  TritVector tv(1);
  for (int r = 0; r < NSTATES; r++) {
    Trits t = to_trits(u8(r));
    for (int pos = 0; pos < TRITS; pos++) {
      tv.set(0, u8(r));
      trit_ok &= tv.get_trit(size_t(pos)) == t[pos];
      for (int nv = -1; nv <= 1; nv++) {
        tv.set(0, u8(r));
        Trits e = t;
        e[pos] = i8(nv);
        trit_ok &= tv.set_trit(size_t(pos), nv) && tv.get(0) == from_trits(e) && valid(tv.get(0));
      }
    }
  }
  CHECK(trit_ok);
  TritVector tf(2);
  tf.set(0, NaR); tf.set(1, from_int(13));
  CHECK(tf.get_trit(0) == TritVector::TRIT_FAULT && !tf.set_trit(3, 1) && tf.get(0) == NaR);
  CHECK(tf.get_trit(5 + 0) == to_trits(from_int(13))[0] && tf.get_trit(5 + 1) == to_trits(from_int(13))[1]);
  CHECK(!tf.set_trit(5, 2));

  // memory footprint
  TritVector fp(200000);
  const double n_trits = 1e6, entropy = n_trits * std::log2(3.0) / 8.0;
  printf("  footprint for 1,000,000 trits:\n");
  printf("    int8 per trit            %9.0f B\n    2 bits per trit          %9.0f B\n", n_trits, n_trits / 4);
  printf("    5 trits/byte (this)      %9zu B  (%.3f bits/trit)\n", fp.footprint(), 8.0 * double(fp.footprint()) / n_trits);
  printf("    entropy limit            %9.0f B  (%.3f bits/trit; ours is +%.2f%%)\n", entropy, std::log2(3.0),
         100.0 * (double(fp.footprint()) / entropy - 1));
  printf("    slack for an arbitrary-size array: at most 63 B total, i.e. %.4f%% of a 1M-trit array\n", 100.0 * 63 / 200000);
}

static void test_swar_exhaustive() {
  printf("\n=== PHASE 5b: SWAR / SIMD vs LUT ALU (bit-exact) ===\n");
  const Tables& T = tables();
  auto lane = [](u64 w, int k) { return u8(w >> (8 * k)); };
  // fault_mask: every byte value in every lane, random neighbours
  bool fm_ok = true;
  for (int b = 0; b < 256; b++)
    for (int k = 0; k < 8; k++)
      for (int rep = 0; rep < 8; rep++) {
        u64 w = rnd();
        w = (w & ~(0xFFULL << (8 * k))) | (u64(b) << (8 * k));
        const u64 m = swar::fault_mask(w);
        for (int j = 0; j < 8; j++) fm_ok &= lane(m, j) == (lane(w, j) >= NSTATES ? 0x80 : 0);
      }
  CHECK(fm_ok);
  // add/sub/sti on all 243x243 valid pairs, in all 8 lanes, random valid neighbours
  bool add_ok = true, sub_ok = true, sti_ok = true;
  for (int a = 0; a < NSTATES; a++)
    for (int b = 0; b < NSTATES; b++) {
      const int k = (a * 7 + b) & 7;  // vary lane position; full lane sweep below
      for (int pass = 0; pass < 2; pass++) {
        u64 x = 0, y = 0;
        for (int j = 0; j < 8; j++) { x |= u64(rnd_valid()) << (8 * j); y |= u64(rnd_valid()) << (8 * j); }
        const int kk = pass ? (k + 3) & 7 : k;
        x = (x & ~(0xFFULL << (8 * kk))) | (u64(a) << (8 * kk));
        y = (y & ~(0xFFULL << (8 * kk))) | (u64(b) << (8 * kk));
        const u64 ra = swar::add_valid(x, y), rs = swar::sub_valid(x, y), rn = swar::sti_valid(x);
        for (int j = 0; j < 8; j++) {
          const int i = (lane(x, j) << 8) | lane(y, j);
          add_ok &= lane(ra, j) == T.bin[B_ADD][i];
          sub_ok &= lane(rs, j) == T.bin[B_SUB][i];
          sti_ok &= lane(rn, j) == T.un[U_STI][lane(x, j)];
        }
      }
    }
  CHECK(add_ok); CHECK(sub_ok); CHECK(sti_ok);
  printf("  SWAR fault_mask / add / sub / sti : lane-exact vs LUT on all pairs\n");

  // every (a,b) byte pair incl. spare states, at every lane offset 0..31, through every kernel
  const size_t NP = 65536, SHIFTS = 32;
  TritVector A(NP + SHIFTS), B(NP + SHIFTS), R(NP + SHIFTS), Ref(NP + SHIFTS);
  for (int sub = 0; sub < 2; sub++) {
    bool all_ok = true;
    for (size_t s = 0; s < SHIFTS; s++) {
      for (size_t i = 0; i < A.size(); i++) { A.set(i, BIAS); B.set(i, BIAS); }
      for (size_t i = 0; i < NP; i++) { A.set(i + s, u8(i >> 8)); B.set(i + s, u8(i & 255)); }
      const size_t fref = kern::addsub(A.data(), B.data(), Ref.data(), A.size(), sub, Kernel::Scalar);
      for (Kernel k : kernels_available()) {
        const size_t f = kern::addsub(A.data(), B.data(), R.data(), A.size(), sub, k);
        all_ok &= f == fref && std::memcmp(R.data(), Ref.data(), A.size()) == 0;
      }
    }
    CHECK(all_ok);
    printf("  all 65536 byte pairs x 32 lane offsets, %s: every kernel == scalar LUT  [%s]\n", sub ? "SUB" : "ADD",
           all_ok ? "ok" : "FAIL");
  }

  // random vectors: awkward sizes, 0% / 1% / 30% spare-state bytes, all kernels
  bool rnd_ok = true;
  const size_t sizes[] = {0, 1, 7, 8, 9, 31, 32, 33, 63, 64, 65, 100, 257, 1000};
  const unsigned densities[] = {0, 10, 300};  // per mille
  for (size_t n : sizes)
    for (unsigned d : densities)
      for (int rep = 0; rep < 20; rep++) {
        TritVector a(n), b(n), ref(n), out(n);
        fill_random(a, d);
        fill_random(b, d);
        for (int sub = 0; sub < 2; sub++) {
          const size_t fref = kern::addsub(a.data(), b.data(), ref.data(), n, sub, Kernel::Scalar);
          for (Kernel k : kernels_available()) {
            const size_t f = sub ? vec_sub(a, b, out, k) : vec_add(a, b, out, k);
            rnd_ok &= f == fref && (n == 0 || std::memcmp(out.data(), ref.data(), n) == 0);
            // in-place: out aliases a
            TritVector ip = a;
            const size_t f2 = sub ? vec_sub(ip, b, ip, k) : vec_add(ip, b, ip, k);
            rnd_ok &= f2 == fref && (n == 0 || std::memcmp(ip.data(), ref.data(), n) == 0);
          }
        }
        rnd_ok &= a.fault_count(Kernel::Scalar) == a.fault_count(Kernel::Swar) &&
                  a.fault_count(Kernel::Swar) == a.fault_count(Kernel::Auto) &&
                  (!kern::have_avx2() || a.fault_count(Kernel::Avx2) == a.fault_count(Kernel::Scalar));
      }
  CHECK(rnd_ok);
  printf("  random vectors (14 sizes x 3 fault densities x 20), incl. in-place: all kernels agree  [%s]\n",
         rnd_ok ? "ok" : "FAIL");

  // STI / NTI / PTI / TMIN / TMAX / MUL / DIV batches vs per-element LUT
  bool gate_ok = true;
  for (size_t n : {size_t(0), size_t(5), size_t(64), size_t(333)})
    for (unsigned d : {0u, 100u}) {
      TritVector a(n), b(n), out;
      fill_random(a, d);
      fill_random(b, d);
      for (int op = 0; op < U_COUNT; op++) {
        const size_t f = vec_unary(UnIdx(op), a, out);
        size_t fr = 0;
        for (size_t i = 0; i < n; i++) { gate_ok &= out.get(i) == T.un[op][a.get(i)]; fr += T.un[op][a.get(i)] >= NSTATES; }
        gate_ok &= f == fr;
      }
      for (int op = 0; op < B_COUNT; op++) {
        const size_t f = vec_binary(BinIdx(op), a, b, out);
        size_t fr = 0;
        for (size_t i = 0; i < n; i++) {
          const u8 e = T.bin[op][(a.get(i) << 8) | b.get(i)];
          gate_ok &= out.get(i) == e;
          fr += e >= NSTATES;
        }
        gate_ok &= f == fr;
      }
    }
  CHECK(gate_ok);
  printf("  batched STI/NTI/PTI/TMIN/TMAX/MUL/DIV/ADD/SUB == per-element LUT  [%s]\n", gate_ok ? "ok" : "FAIL");
}

static void test_bulk_faults() {
  printf("\n=== PHASE 5c: bulk fault handling ===\n");
  const size_t N = 1000;
  // forced overflow / underflow across a whole array, sticky through a second op
  TritVector hi(N, from_int(121)), lo(N, from_int(-121)), one(N, from_int(1)), mone(N, from_int(-1)), out, out2;
  for (Kernel k : kernels_available()) {
    size_t f = vec_add(hi, one, out, k);
    bool ok = f == N;
    for (size_t i = 0; i < N; i++) ok &= out.get(i) == OVF_POS;
    f = vec_add(lo, mone, out, k);
    ok &= f == N;
    for (size_t i = 0; i < N; i++) ok &= out.get(i) == OVF_NEG;
    f = vec_sub(lo, one, out, k);  // -121 - 1
    ok &= f == N && out.get(0) == OVF_NEG;
    f = vec_sub(hi, mone, out, k);  // 121 + 1
    ok &= f == N && out.get(0) == OVF_POS;
    f = vec_add(hi, mone, out, k);  // 120: fine
    ok &= f == 0 && out.get(0) == from_int(120);
    vec_add(hi, one, out, k);       // all OVF_POS ...
    f = vec_add(out, mone, out2, k);  // ... stay OVF_POS (sticky), no new "fault" cause but still faulted words
    ok &= f == N && out2.get(N - 1) == OVF_POS;
    CHECK(ok);
    printf("  %-10s 121+1 / -121+-1 / sticky propagation over %zu words: %s\n", kernel_name(k), N, ok ? "ok" : "FAIL");
  }
  // flag code used as data -> ILLEGAL_ENC, error code beats flag code
  TritVector a(70), b(70);
  a.set(3, CARRY_POS); a.set(40, NaR); a.set(41, SYSCALL); b.set(41, NaR); b.set(66, OVF_NEG);
  bool enc_ok = true;
  for (Kernel k : kernels_available()) {
    vec_add(a, b, out, k);
    enc_ok &= out.get(3) == ILLEGAL_ENC && out.get(40) == NaR && out.get(41) == NaR && out.get(66) == OVF_NEG &&
              out.get(0) == BIAS && out.get(69) == BIAS;
  }
  CHECK(enc_ok);

  // fault scan + trap delivery to the CPU
  TritVector v(1000, from_int(5));
  const size_t pos[] = {0, 7, 8, 500, 999};
  for (size_t p : pos) v.set(p, NaR);
  v.set(501, OVF_POS);
  bool scan_ok = v.first_fault() == 0 && TritVector(10).first_fault() == 10;
  for (Kernel k : kernels_available()) scan_ok &= v.fault_count(k) == 6;
  CHECK(scan_ok);
  Cpu cpu;
  const size_t raised = v.raise_faults(cpu);
  CHECK(raised == 6 && cpu.trap_count[NaR - NaR] == 5 && cpu.trap_count[OVF_POS - NaR] == 1);
  CHECK(cpu.log.size() == 6 && cpu.log[0].pc == 0 && cpu.log[3].pc == 500 && cpu.log[4].pc == 501 && cpu.log[5].pc == 999);
  CHECK(cpu.pc == 0 && !cpu.halted);
  TritVector h(100, BIAS);
  h.set(10, NaR); h.set(20, BUS_FAULT); h.set(30, NaR);  // BUS_FAULT halts under the default policy
  Cpu c2;
  const size_t r2 = h.raise_faults(c2);
  CHECK(r2 == 2 && c2.halted && c2.log.back().pc == 20);
  printf("  fault_count/first_fault/raise_faults -> Cpu trap log (positions 0,7,8,500,501,999): ok\n");
}

// ---------------------------------------------------------------------------
// Benchmarks
// ---------------------------------------------------------------------------
// Native baselines are built with O3 so the compiler may auto-vectorize them
// (at plain -O2 GCC emits scalar code, which would be a strawman), with int16
// intermediates (8 words per SSE register) and, where available, the SAME AVX2
// ISA as our hand kernel, so the comparison is ISA-for-ISA.
#if defined(__GNUC__) && !defined(__clang__)
#define BCT_O3 __attribute__((optimize("O3")))
#else
#define BCT_O3
#endif
// (1) What a binary programmer writes on the raw bytes: valid inputs only, no
//     input-fault handling, overflow -> fault code. Same outputs as ADD for valid input.
#define BCT_NATIVE_ADD_LOOP                                                       \
  for (size_t i = 0; i < n; i++) {                                                \
    const int16_t s = int16_t(int16_t(a[i]) + int16_t(b[i]) - BIAS);              \
    u8 r = u8(s);                                                                 \
    r = s < 0 ? u8(OVF_NEG) : r;                                                  \
    r = s > 242 ? u8(OVF_POS) : r;                                                \
    o[i] = r;                                                                     \
  }
// (2) Memory-bandwidth ceiling: wrapping byte add, no semantics at all.
#define BCT_NATIVE_WRAP_LOOP for (size_t i = 0; i < n; i++) o[i] = u8(a[i] + b[i]);
#define BCT_NATIVE_SIG const u8* __restrict a, const u8* __restrict b, u8* __restrict o, size_t n
__attribute__((noinline)) BCT_O3 static void native_add_sse2(BCT_NATIVE_SIG) { BCT_NATIVE_ADD_LOOP }
__attribute__((noinline)) BCT_O3 static void native_wrap_sse2(BCT_NATIVE_SIG) { BCT_NATIVE_WRAP_LOOP }
#if BCT_X86
__attribute__((noinline, target("avx2"))) BCT_O3 static void native_add_avx2(BCT_NATIVE_SIG) { BCT_NATIVE_ADD_LOOP }
__attribute__((noinline, target("avx2"))) BCT_O3 static void native_wrap_avx2(BCT_NATIVE_SIG) { BCT_NATIVE_WRAP_LOOP }
#endif
template <class P> static inline void clobber(P* p) {
#if defined(__GNUC__)
  asm volatile("" : : "r"(p) : "memory");
#else
  (void)p;
#endif
}
template <class F> static double best_ns_per_word(size_t n, double min_words, F&& f) {
  const size_t reps = std::max<size_t>(1, size_t(min_words / double(n)));
  f();  // warm-up / page-in
  double best = 1e30;
  for (int trial = 0; trial < 3; trial++) {
    auto t0 = std::chrono::steady_clock::now();
    for (size_t r = 0; r < reps; r++) f();
    auto t1 = std::chrono::steady_clock::now();
    best = std::min(best, std::chrono::duration<double, std::nano>(t1 - t0).count() / (double(reps) * double(n)));
  }
  return best;
}

static void bench_packed() {
  printf("\n=== PHASE 5d: bulk ADD throughput, packed arrays (best of 3) ===\n");
  printf("  AVX2 kernel: %s | ns/word (1 word = 5 trits), GB/s counts 3 bytes touched per word\n",
         kern::have_avx2() ? "available" : "NOT available (SWAR only)");
  const size_t sizes[] = {8192, 196608, 8388608, 33554432};
  for (size_t n : sizes) {
    TritVector a(n), b(n), o(n);
    fill_random(a, 0);
    fill_random(b, 0);
    printf("  n = %9zu words (%zu trits), working set %.1f MB\n", n, n * 5, 3.0 * double(n) / (1 << 20));
    {  // the baselines must compute the same bytes as ADD, or the comparison is meaningless
      TritVector ref(n), chk(n);
      vec_add(a, b, ref, Kernel::Scalar);
      native_add_sse2(a.data(), b.data(), chk.data(), n);
      CHECK(std::memcmp(ref.data(), chk.data(), n) == 0);
#if BCT_X86
      if (kern::have_avx2()) {
        native_add_avx2(a.data(), b.data(), chk.data(), n);
        CHECK(std::memcmp(ref.data(), chk.data(), n) == 0);
      }
#endif
    }
    const double minw = 1.5e8;
    auto line = [&](const char* name, double ns) {
      printf("    %-22s %7.3f ns/word  %7.2f GB/s\n", name, ns, 3.0 / ns);
    };
    for (Kernel k : kernels_available()) {
      if (k == Kernel::Auto) continue;
      line(kernel_name(k), best_ns_per_word(n, minw, [&] {
             size_t f = vec_add(a, b, o, k);
             clobber(&f); clobber(o.data());
           }));
    }
    line("native add SSE2 (O3)", best_ns_per_word(n, minw, [&] {
           native_add_sse2(a.data(), b.data(), o.data(), n);
           clobber(o.data());
         }));
#if BCT_X86
    if (kern::have_avx2()) {
      line("native add AVX2 (O3)", best_ns_per_word(n, minw, [&] {
             native_add_avx2(a.data(), b.data(), o.data(), n);
             clobber(o.data());
           }));
      line("byte-add ceiling AVX2", best_ns_per_word(n, minw, [&] {
             native_wrap_avx2(a.data(), b.data(), o.data(), n);
             clobber(o.data());
           }));
    }
#endif
    (void)native_wrap_sse2;
  }
  // fault density: slow path cost (spare-state inputs force LUT re-run of the chunk)
  {
    const size_t n = 1 << 18;
    printf("  fault-density sensitivity, n = %zu words (L2-resident), SWAR-64 / AVX2 ns per word:\n", n);
    for (unsigned d : {0u, 1u, 10u, 100u}) {
      TritVector a(n), b(n), o(n);
      fill_random(a, d);
      fill_random(b, d);
      double t[3];
      int idx = 0;
      for (Kernel k : {Kernel::Scalar, Kernel::Swar, Kernel::Avx2}) {
        Kernel kk = (k == Kernel::Avx2 && !kern::have_avx2()) ? Kernel::Swar : k;
        t[idx++] = best_ns_per_word(n, 5e7, [&] { size_t f = vec_add(a, b, o, kk); clobber(&f); clobber(o.data()); });
      }
      printf("    %5.1f%% spare-state bytes: scalar %.3f | SWAR %.3f | AVX2 %.3f\n", d / 10.0, t[0], t[1], t[2]);
    }
  }
  // fault scan
  {
    const size_t n = 1 << 25;
    TritVector a(n);
    fill_random(a, 0);
    printf("  fault_count scan, %zu words (%.0f MB):", n, double(n) / (1 << 20));
    for (Kernel k : kernels_available()) {
      if (k == Kernel::Auto) continue;
      const double ns = best_ns_per_word(n, 2e8, [&] { size_t f = a.fault_count(k); clobber(&f); });
      printf("  %s %.3f ns/word (%.1f GB/s)", kernel_name(k), ns, 1.0 / ns);
    }
    printf("\n");
  }
}

int main(int argc, char** argv) {
  bool full = false, bench = true;
  for (int i = 1; i < argc; i++) {
    full |= std::string(argv[i]) == "--table";
    if (std::string(argv[i]) == "--no-bench") bench = false;
  }
  phase1_report(full);
  test_alu();
  demo_compiler();
  test_faults();
  test_packed_storage();
  test_swar_exhaustive();
  test_bulk_faults();
  if (bench) {
    benchmark();
    bench_packed();
  }
  printf("\nTOTAL: %d checks passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}

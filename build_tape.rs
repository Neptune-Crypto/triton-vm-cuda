//! Turns constraint circuits into a "tape": a linear program for the small
//! virtual machine in `cuda/tape.cu`, which evaluates it for every row.
//!
//! A value is one word (base field element) or three (extension field
//! element) of the machine's per-thread memory. Words are reused once their
//! value is dead.

use std::collections::HashMap;

use constraint_circuit::BinOp;
use constraint_circuit::CircuitExpression;
use constraint_circuit::ConstraintCircuit;
use constraint_circuit::DualRowIndicator;
use constraint_circuit::InputIndicator;
use constraint_circuit::SingleRowIndicator;
use twenty_first::prelude::*;

pub const LD_MAIN_CUR: u8 = 0;
pub const LD_MAIN_NEXT: u8 = 1;
pub const LD_AUX_CUR: u8 = 2;
pub const LD_AUX_NEXT: u8 = 3;
pub const LD_CHALLENGE: u8 = 4;
pub const LD_CONST_B: u8 = 5;
pub const LD_CONST_X: u8 = 6;
pub const ADD_BB: u8 = 7;
pub const SUB_BB: u8 = 8;
pub const MUL_BB: u8 = 9;
pub const NEG_B: u8 = 10;
pub const ADD_XX: u8 = 11;
pub const SUB_XX: u8 = 12;
pub const MUL_XX: u8 = 13;
pub const NEG_X: u8 = 14;
pub const ADD_XB: u8 = 15;
pub const SUB_XB: u8 = 16;
pub const SUB_BX: u8 = 17;
pub const MUL_XB: u8 = 18;
pub const ACC_B: u8 = 19;
pub const ACC_X: u8 = 20;
pub const END_SECTION: u8 = 21;
pub const STORE_B: u8 = 22;
pub const STORE_X: u8 = 23;
pub const STORE_B_AS_X: u8 = 24;

/// The second argument of an accumulating operation is the number of the
/// weight, and, from this bit on, the class of the accumulator.
pub const ACC_CLASS_SHIFT: usize = 12;

pub trait TapeInput {
    /// The opcode that loads the input, the input's column, and its width.
    fn load(&self) -> (u8, usize, usize);
}

impl TapeInput for SingleRowIndicator {
    fn load(&self) -> (u8, usize, usize) {
        match *self {
            Self::Main(i) => (LD_MAIN_CUR, i, 1),
            Self::Aux(i) => (LD_AUX_CUR, i, 3),
        }
    }
}

impl TapeInput for DualRowIndicator {
    fn load(&self) -> (u8, usize, usize) {
        match *self {
            Self::CurrentMain(i) => (LD_MAIN_CUR, i, 1),
            Self::CurrentAux(i) => (LD_AUX_CUR, i, 3),
            Self::NextMain(i) => (LD_MAIN_NEXT, i, 1),
            Self::NextAux(i) => (LD_AUX_NEXT, i, 3),
        }
    }
}

type Value = usize;

/// An operand address with this bit set is an offset into the constants.
pub const CONSTANT_OPERAND: usize = 1 << 15;

/// An operand address with this bit set is an offset into the challenges'
/// base field elements.
pub const CHALLENGE_OPERAND: usize = 1 << 14;

/// An operand address with this bit set, and none of the above, is an element
/// of a table: the next two bits are the opcode of the operation that would
/// load the element, the bits below them are its column.
pub const TABLE_OPERAND: usize = 1 << 13;
const TABLE_OPERAND_KIND_SHIFT: usize = 11;

pub const TABLE_OPERAND_COLUMN_MASK: u64 = (1 << TABLE_OPERAND_KIND_SHIFT) - 1;

/// The operands of an encoded operation that are elements of the main table:
/// where the operand's address is in the operation, and the element's column.
pub fn main_table_operands(op: u64) -> Vec<(u32, u64)> {
    let code = (op & 0xFF) as u8;
    let a_is_operand = code > LD_CONST_X && code != END_SECTION;
    let b_is_operand = code > LD_CONST_X && code < ACC_B;
    let is_main_table_element = |address: u64| {
        let kind_bits = CONSTANT_OPERAND | CHALLENGE_OPERAND | TABLE_OPERAND;
        let aux_table_bit = usize::from(LD_AUX_CUR) << TABLE_OPERAND_KIND_SHIFT;
        address & (kind_bits | aux_table_bit) as u64 == TABLE_OPERAND as u64
    };
    [(32, a_is_operand), (48, b_is_operand)]
        .into_iter()
        .filter(|&(_, is_operand)| is_operand)
        .map(|(shift, _)| (shift, (op >> shift) & 0xFFFF))
        .filter(|&(_, address)| is_main_table_element(address))
        .map(|(shift, address)| (shift, address & TABLE_OPERAND_COLUMN_MASK))
        .collect()
}

/// The columns of the main table and of the auxiliary table that the
/// encoded operations read, in ascending order.
pub fn table_columns(ops: &[u64]) -> [Vec<usize>; 2] {
    let mut columns = [vec![], vec![]];
    for &op in ops {
        let code = (op & 0xFF) as u8;
        let a_is_operand = code > LD_CONST_X && code != END_SECTION;
        let b_is_operand = code > LD_CONST_X && code < ACC_B;
        for (shift, is_operand) in [(32, a_is_operand), (48, b_is_operand)] {
            let address = ((op >> shift) & 0xFFFF) as usize;
            let kind_bits = CONSTANT_OPERAND | CHALLENGE_OPERAND | TABLE_OPERAND;
            if is_operand && address & kind_bits == TABLE_OPERAND {
                let is_aux = address & (usize::from(LD_AUX_CUR) << TABLE_OPERAND_KIND_SHIFT) != 0;
                let column = address & TABLE_OPERAND_COLUMN_MASK as usize;
                columns[usize::from(is_aux)].push(column);
            }
        }
    }
    for columns in &mut columns {
        columns.sort_unstable();
        columns.dedup();
    }
    columns
}

#[derive(Debug, Copy, Clone)]
enum Arg {
    None,
    Value(Value),
    Immediate(usize),
}

#[derive(Debug, Copy, Clone)]
struct Op {
    code: u8,
    dst: Option<Value>,
    a: Arg,
    b: Arg,
}

#[derive(Debug, Default, Clone)]
pub struct TapeBuilder {
    ops: Vec<Op>,
    widths: Vec<usize>,

    /// Where the machine finds the values that are constants, challenges, or
    /// elements of the tables: those are operands the machine reads from
    /// where they are, see [`CONSTANT_OPERAND`], [`CHALLENGE_OPERAND`], and
    /// [`TABLE_OPERAND`].
    pooled: Vec<Option<usize>>,
    pub constants: Vec<u64>,

    /// The values of the current section's inputs, challenges, and constants.
    leafs: HashMap<(u8, usize), Value>,

    /// The values of the current section's nodes, by the node's ID.
    nodes: HashMap<u64, Value>,
}

#[derive(Debug)]
pub struct Tape {
    /// One word per operation: the opcode in the lowest 8 bits, the flags
    /// in the next 8 bits (see [`TapeBuilder::finish`]), then the destination
    /// and the two arguments, 16 bits each.
    pub ops: Vec<u64>,

    /// The number of operations.
    pub num_ops: usize,

    /// The number of runs.
    pub num_runs: usize,
    pub constants: Vec<u64>,
    pub num_words: usize,

    /// The number of store operations.
    pub num_stores: usize,
}

impl TapeBuilder {
    fn value(&mut self, width: usize) -> Value {
        self.widths.push(width);
        self.pooled.push(None);
        self.widths.len() - 1
    }

    fn push(&mut self, code: u8, width: usize, a: Arg, b: Arg) -> Value {
        let dst = self.value(width);
        self.ops.push(Op {
            code,
            dst: Some(dst),
            a,
            b,
        });
        dst
    }

    fn leaf(&mut self, code: u8, index: usize, width: usize) -> Value {
        if let Some(&value) = self.leafs.get(&(code, index)) {
            return value;
        }
        let value = match code {
            LD_CONST_B | LD_CONST_X => {
                assert!(index + width <= CHALLENGE_OPERAND);
                let value = self.value(width);
                self.pooled[value] = Some(CONSTANT_OPERAND | index);
                value
            }
            LD_CHALLENGE => {
                assert!(3 * index + width <= CHALLENGE_OPERAND);
                let value = self.value(width);
                self.pooled[value] = Some(CHALLENGE_OPERAND | (3 * index));
                value
            }
            _ => {
                assert!(code <= LD_AUX_NEXT && index < 1 << TABLE_OPERAND_KIND_SHIFT);
                let value = self.value(width);
                let kind = usize::from(code) << TABLE_OPERAND_KIND_SHIFT;
                self.pooled[value] = Some(TABLE_OPERAND | kind | index);
                value
            }
        };
        self.leafs.insert((code, index), value);
        value
    }

    fn constant(&mut self, words: &[u64]) -> usize {
        if let Some(position) = self.constants.windows(words.len()).position(|w| w == words) {
            return position;
        }
        self.constants.extend_from_slice(words);
        self.constants.len() - words.len()
    }

    /// The value of a circuit's node.
    pub fn evaluate<II: InputIndicator + TapeInput>(
        &mut self,
        circuit: &ConstraintCircuit<II>,
    ) -> Value {
        let (binop, lhs, rhs) = match &circuit.expression {
            CircuitExpression::BConst(bfe) => {
                let index = self.constant(&[bfe.raw_u64()]);
                return self.leaf(LD_CONST_B, index, 1);
            }
            CircuitExpression::XConst(xfe) => {
                let index = self.constant(&xfe.coefficients.map(|c| c.raw_u64()));
                return self.leaf(LD_CONST_X, index, 3);
            }
            CircuitExpression::Input(input) => {
                let (code, column, width) = input.load();
                return self.leaf(code, column, width);
            }
            CircuitExpression::Challenge(i) => return self.leaf(LD_CHALLENGE, *i, 3),
            CircuitExpression::BinOp(binop, lhs, rhs) => (binop, lhs.borrow(), rhs.borrow()),
        };
        if let Some(&value) = self.nodes.get(&circuit.id) {
            return value;
        }

        // Multiplying by the constant -1 is how the circuits express negation
        // and subtraction.
        let is_minus_one = |circuit: &ConstraintCircuit<II>| matches!(circuit.expression, CircuitExpression::BConst(c) if c == BFieldElement::new(BFieldElement::MAX));
        let negated_operand = |this: &mut Self, circuit: &ConstraintCircuit<II>| {
            let CircuitExpression::BinOp(BinOp::Mul, lhs, rhs) = &circuit.expression else {
                return None;
            };
            let (lhs, rhs) = (lhs.borrow(), rhs.borrow());
            if is_minus_one(&lhs) {
                Some(this.evaluate(&rhs))
            } else if is_minus_one(&rhs) {
                Some(this.evaluate(&lhs))
            } else {
                None
            }
        };

        let value = match binop {
            BinOp::Add => {
                if let Some(subtrahend) = negated_operand(self, &rhs) {
                    let minuend = self.evaluate(&lhs);
                    self.subtract(minuend, subtrahend)
                } else if let Some(subtrahend) = negated_operand(self, &lhs) {
                    let minuend = self.evaluate(&rhs);
                    self.subtract(minuend, subtrahend)
                } else {
                    let (a, b) = (self.evaluate(&lhs), self.evaluate(&rhs));
                    self.commutative(a, b, ADD_BB, ADD_XX, ADD_XB)
                }
            }
            BinOp::Mul => {
                if is_minus_one(&lhs) {
                    let operand = self.evaluate(&rhs);
                    self.negate(operand)
                } else if is_minus_one(&rhs) {
                    let operand = self.evaluate(&lhs);
                    self.negate(operand)
                } else {
                    let (a, b) = (self.evaluate(&lhs), self.evaluate(&rhs));
                    self.commutative(a, b, MUL_BB, MUL_XX, MUL_XB)
                }
            }
        };
        self.nodes.insert(circuit.id, value);
        value
    }

    fn commutative(&mut self, a: Value, b: Value, bb: u8, xx: u8, xb: u8) -> Value {
        match (self.widths[a], self.widths[b]) {
            (1, 1) => self.push(bb, 1, Arg::Value(a), Arg::Value(b)),
            (3, 3) => self.push(xx, 3, Arg::Value(a), Arg::Value(b)),
            (3, 1) => self.push(xb, 3, Arg::Value(a), Arg::Value(b)),
            (1, 3) => self.push(xb, 3, Arg::Value(b), Arg::Value(a)),
            _ => unreachable!(),
        }
    }

    fn subtract(&mut self, a: Value, b: Value) -> Value {
        let (code, width) = match (self.widths[a], self.widths[b]) {
            (1, 1) => (SUB_BB, 1),
            (3, 3) => (SUB_XX, 3),
            (3, 1) => (SUB_XB, 3),
            (1, 3) => (SUB_BX, 3),
            _ => unreachable!(),
        };
        self.push(code, width, Arg::Value(a), Arg::Value(b))
    }

    fn negate(&mut self, a: Value) -> Value {
        let (code, width) = if self.widths[a] == 1 {
            (NEG_B, 1)
        } else {
            (NEG_X, 3)
        };
        self.push(code, width, Arg::Value(a), Arg::None)
    }

    /// Adds the value times weight number `weight` to the accumulator of
    /// the given class.
    pub fn accumulate(&mut self, value: Value, weight: usize, class: usize) {
        assert!(weight < 1 << ACC_CLASS_SHIFT && class < 1 << (16 - ACC_CLASS_SHIFT));
        let code = if self.widths[value] == 1 {
            ACC_B
        } else {
            ACC_X
        };
        self.ops.push(Op {
            code,
            dst: None,
            a: Arg::Value(value),
            b: Arg::Immediate(weight | (class << ACC_CLASS_SHIFT)),
        });
    }

    /// Writes the value to the given column of the output table, whose
    /// elements have the given width.
    pub fn store(&mut self, value: Value, column: usize, width: usize) {
        let code = match (self.widths[value], width) {
            (1, 1) => STORE_B,
            (3, 3) => STORE_X,
            (1, 3) => STORE_B_AS_X,
            _ => panic!("cannot store an extension field element in a base field column"),
        };
        self.ops.push(Op {
            code,
            dst: None,
            a: Arg::Value(value),
            b: Arg::Immediate(column),
        });
    }

    /// Forgets the nodes' values: the next circuit's node IDs are unrelated to
    /// the ones seen so far.
    pub fn forget_nodes(&mut self) {
        self.nodes.clear();
    }

    /// Ends a section: node IDs are only unique within one.
    pub fn end_section(&mut self, section: usize, emit: bool) {
        if emit {
            self.ops.push(Op {
                code: END_SECTION,
                dst: None,
                a: Arg::Immediate(section),
                b: Arg::None,
            });
        }
        self.nodes.clear();
        // Loading a leaf again is cheap; keeping it alive across sections
        // costs memory in every thread.
        self.leafs.clear();
    }

    /// Reorders the operations of every section such that operations with
    /// the same opcode follow each other more often, which makes for fewer,
    /// longer runs. An operation is moved forward by at most `window`
    /// operations: the further values are computed ahead of their use, the
    /// more memory the tape needs.
    pub fn schedule(&mut self, window: usize) {
        let mut scheduled_ops = Vec::with_capacity(self.ops.len());
        let mut section_start = 0;
        while section_start < self.ops.len() {
            let section_len = self.ops[section_start..]
                .iter()
                .position(|op| op.code == END_SECTION)
                .unwrap_or(self.ops.len() - section_start);
            let section = &self.ops[section_start..section_start + section_len];

            let producer = section
                .iter()
                .enumerate()
                .filter_map(|(i, op)| op.dst.map(|dst| (dst, i)))
                .collect::<HashMap<_, _>>();
            let dependencies = |op: &Op| {
                [op.a, op.b].into_iter().filter_map(|arg| match arg {
                    Arg::Value(value) => producer.get(&value).copied(),
                    _ => None,
                })
            };

            let mut is_scheduled = vec![false; section.len()];
            let mut first_unscheduled = 0;
            let mut current_code = None;
            while first_unscheduled < section.len() {
                // The first unscheduled operation is always ready: all the
                // operations before it have been scheduled.
                let candidates =
                    first_unscheduled..(first_unscheduled + window + 1).min(section.len());
                let next = candidates
                    .filter(|&i| !is_scheduled[i] && Some(section[i].code) == current_code)
                    .find(|&i| dependencies(&section[i]).all(|dependency| is_scheduled[dependency]))
                    .unwrap_or(first_unscheduled);
                is_scheduled[next] = true;
                current_code = Some(section[next].code);
                scheduled_ops.push(section[next]);
                while first_unscheduled < section.len() && is_scheduled[first_unscheduled] {
                    first_unscheduled += 1;
                }
            }

            section_start += section_len;
            if section_start < self.ops.len() {
                scheduled_ops.push(self.ops[section_start]);
                section_start += 1;
            }
        }
        assert_eq!(self.ops.len(), scheduled_ops.len());
        self.ops = scheduled_ops;
    }

    /// Assigns memory to the values and encodes the operations.
    ///
    /// The machine keeps the results of the previous two operations that
    /// have a result in registers. An operand that is one of them is read
    /// from there, which is flagged in the operation's opcode; a result that
    /// is only ever read that way needs no memory.
    pub fn finish(self) -> Tape {
        const OPERAND_A_IS_PREVIOUS_RESULT: usize = 1 << 8;
        const OPERAND_B_IS_PREVIOUS_RESULT: usize = 1 << 9;
        const RESULT_NEEDS_MEMORY: usize = 1 << 10;
        const OPERAND_A_IS_RESULT_BEFORE_PREVIOUS: usize = 1 << 11;
        const OPERAND_B_IS_RESULT_BEFORE_PREVIOUS: usize = 1 << 12;

        // which of the two registers, if any, holds each operation's operands
        let mut registers = [None, None];
        let mut operand_registers = vec![];
        for op in &self.ops {
            let register = |arg: Arg| match arg {
                Arg::Value(value) => registers.iter().position(|&r| r == Some(value)),
                _ => None,
            };
            operand_registers.push([register(op.a), register(op.b)]);
            if op.dst.is_some() {
                registers = [op.dst, registers[0]];
            }
        }

        // the last operation that reads a value from memory, if any
        let mut last_use = vec![None; self.widths.len()];
        for (i, op) in self.ops.iter().enumerate() {
            for (arg, register) in [op.a, op.b].into_iter().zip(operand_registers[i]) {
                if let Arg::Value(value) = arg
                    && register.is_none()
                    && self.pooled[value].is_none()
                {
                    last_use[value] = Some(i);
                }
            }
        }

        let mut address = vec![usize::MAX; self.widths.len()];
        let mut free: [Vec<usize>; 4] = Default::default();
        let mut num_words = 0;
        let mut ops = vec![];
        for (i, op) in self.ops.iter().enumerate() {
            // Operands die before the destination is assigned: an operation
            // reads all of its operands before it writes.
            let mut dying = vec![];
            for arg in [op.a, op.b] {
                if let Arg::Value(value) = arg
                    && last_use[value] == Some(i)
                    && !dying.contains(&value)
                {
                    dying.push(value);
                }
            }
            for value in dying {
                free[self.widths[value]].push(address[value]);
            }

            let mut flags = 0;
            let mut dst_address = 0;
            if let Some(dst) = op.dst
                && last_use[dst].is_some()
            {
                let width = self.widths[dst];
                dst_address = free[width].pop().unwrap_or_else(|| {
                    num_words += width;
                    num_words - width
                });
                address[dst] = dst_address;
                flags |= RESULT_NEEDS_MEMORY;
            }
            let [register_a, register_b] = operand_registers[i];
            flags |= match register_a {
                Some(0) => OPERAND_A_IS_PREVIOUS_RESULT,
                Some(_) => OPERAND_A_IS_RESULT_BEFORE_PREVIOUS,
                None => 0,
            };
            flags |= match register_b {
                Some(0) => OPERAND_B_IS_PREVIOUS_RESULT,
                Some(_) => OPERAND_B_IS_RESULT_BEFORE_PREVIOUS,
                None => 0,
            };

            let encode = |arg: Arg, register: Option<usize>| match (arg, register) {
                (Arg::Value(_), Some(_)) => 0,
                (Arg::Value(value), None) => self.pooled[value].unwrap_or(address[value]),
                (Arg::None, _) => 0,
                (Arg::Immediate(immediate), _) => immediate,
            };
            let (a, b) = (encode(op.a, register_a), encode(op.b, register_b));
            let fields = [usize::from(op.code) | flags, dst_address, a, b];
            assert!(
                fields.iter().all(|&field| field < 1 << 16),
                "tape field overflow: {fields:?}"
            );
            ops.push(
                fields
                    .iter()
                    .rev()
                    .fold(0, |word, &field| (word << 16) | field as u64),
            );
        }

        assert!(num_words <= TABLE_OPERAND);

        // Operations that follow each other rarely have the same opcode and
        // flags: grouping them into runs with a common header does not pay.
        let num_ops = ops.len();
        let num_runs = num_ops;
        let runs = ops;

        let num_stores = self.ops.iter().filter(|op| op.code >= STORE_B).count();
        Tape {
            ops: runs,
            num_ops,
            num_runs,
            constants: self.constants,
            num_words,
            num_stores,
        }
    }
}

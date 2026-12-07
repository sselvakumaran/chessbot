#pragma once

#include "engine.cpp"
#include <unordered_map>
#include <vector>
#include <cstdlib>
#include <cassert>

// maximum amount of moves is technically 218;
// but adds a lot of bloat to modeling.
// either limit to 128 or 256 for total tokens,
// then run multiple times if called for.
// note: since moves aren't positional they don't increase parameter counts.
// (but does increase compute)

constexpr int MAX_MOVES_CAPACITY = 256;

enum class GameResult: uint8_t {
  ONGOING = 0,
  CHECKMATE = 1,
  STALEMATE = 2,
  DRAW_OOM = 3,
  DRAW_REPETITION = 4,
  DRAW_INSUFFICIENT = 5
};

template <class T>
struct Arena {
  std::vector<T> buffer;
  int offset = 0;

  Arena(size_t capacity) : buffer(capacity) {}

  int alloc(int k = 1) {
    size_t need = (size_t) offset + (size_t) k;
    assert(need <= (size_t) INT32_MAX);
    if (need > buffer.size()) {
      size_t next = std::max(need, std::max<size_t>(buffer.size() * 2, 1024));
      buffer.resize(next);
    }
    int i = offset;
    offset += k;
    return i;
  }
  void reset() {
    offset = 0;
  }
  T& operator[](int i) {
    return buffer[i];
  }
  const T& operator[](int i) const {
    return buffer[i];
  }
};

struct State {
  Board board;
  int32_t parent_state;
  int32_t actions_offset;
  int32_t num_actions;
  uint64_t history_hash;
  uint8_t repetition_count;
  uint8_t halfmove_clock;
  GameResult result;
};

struct Action {
  int32_t parent_offset;
  int32_t child_offset;
  Move move;
};

class ChessInterface {
public:
  ChessInterface(int sim_cap = 64) :
    states_(std::min<size_t>((size_t) sim_cap + 1, 65536)),
    actions_(std::min<size_t>(((size_t) sim_cap + 1) * MAX_MOVES_CAPACITY, (size_t) 65536 * 64))
  {
    reset();
  }

  void reset() {
    root_board_ = init_board();
    seen_.clear();
    seen_[root_board_.hash] = 1;
    history_hash_ = history_entry(root_board_.hash, 1);
    halfmove_clock_ = 0;
    reset_tree();
  }

  void copy_game_from(const ChessInterface& src) {
    root_board_ = src.root_board_;
    seen_ = src.seen_;
    history_hash_ = src.history_hash_;
    halfmove_clock_ = src.halfmove_clock_;
    reset_tree();
  }

  GameResult play(int root_action) {
    assert(states_[0].result == GameResult::ONGOING && root_action >= 0 && root_action < states_[0].num_actions);
    Move move = actions_[states_[0].actions_offset + root_action].move;
    bool halfmove_reset = reset_halfmove_clock(root_board_, move);
    make_move(root_board_, move);
    halfmove_clock_ = halfmove_reset ? 0 : halfmove_clock_ + 1;
    int count = seen_[root_board_.hash]++;
    history_hash_ = halfmove_reset ? history_entry(root_board_.hash, 1)
      : history_hash_ ^ history_entry(root_board_.hash, count)
                      ^ history_entry(root_board_.hash, count + 1);
    reset_tree();
    return states_[0].result;
  }

  void reset_tree() {
    states_.reset();
    actions_.reset();
    add_state_node(
      root_board_,
      -1,
      halfmove_clock_,
      repetition_count_base(root_board_.hash)
    );
  }

  int get_child_idx(int action_idx) {
    if (actions_[action_idx].child_offset >= 0)
      return actions_[action_idx].child_offset;
    int parent_offset = actions_[action_idx].parent_offset;
    Move move = actions_[action_idx].move;
    Board board = states_[parent_offset].board;
    make_move(board, move);
    uint8_t halfmove_clock = reset_halfmove_clock(
      states_[parent_offset].board, move
    ) ? 0 : states_[parent_offset].halfmove_clock + 1;
    int child = add_state_node(
      board,
      parent_offset,
      halfmove_clock,
      repetition_count_simulated(board.hash, parent_offset)
    );
    actions_[action_idx].child_offset = child;
    return child;
  }

  int num_actions(int s) { return states_[s].num_actions; }
  int actions_offset(int s) { return states_[s].actions_offset; }
  int state_result(int s) { return (int) states_[s].result; }
  uint64_t state_hash(int s) { return states_[s].board.hash; }
  void search_key(int s, uint64_t* out) const {
    out[0] = states_[s].board.hash;
    out[1] = states_[s].history_hash;
    out[2] = states_[s].halfmove_clock;
  }
  bool state_in_check(int s) const {
    const Board& board = states_[s].board;
    return ::in_check(board, board.to_move);
  }
  int to_move() const { return (int) root_board_.to_move; }

  void action_flags(int s, uint8_t* out) const {
    const State& state = states_[s];
    for (int i = 0; i < state.num_actions; i++) {
      Move move = actions_[state.actions_offset + i].move;
      uint8_t flags = 0;
      if (state.board.mailbox[move.to()] != 0 || move.flag() == MoveFlag::ENPASSANT)
        flags |= 1;
      if (move.flag() == MoveFlag::PROMOTION)
        flags |= 2;
      Board board = state.board;
      make_move(board, move);
      if (::in_check(board, board.to_move))
        flags |= 4;
      out[i] = flags;
    }
  }

  int encode(
    int s_idx, 
    uint8_t* board_out,
    uint8_t* castling_out,
    int8_t* en_passant_square_out,
    uint8_t* repetition_count_out,
    uint8_t* halfmove_clock_out,
    uint8_t* moves_out,
    int32_t* num_moves_out
  ) const {
    const State& s = states_[s_idx];
    const Board& board = s.board;
    const bool flip = board.to_move == PieceColor::BLACK;
    const auto canon = [&](uint8_t sq) { return flip ? (sq ^ 0b111000) : sq; };

    for (int i = 0; i < 64; i++) {
      uint8_t c = board.mailbox[canon(i)];
      board_out[i] = (flip && c) ? (c <= 6 ? c + 6 : c - 6) : c;
    }

    const uint8_t castling = board.castling;
    castling_out[0] = flip 
      ? (((castling >> 2) & 0b11) | ((castling & 0b11) << 2)) 
      : castling;
    en_passant_square_out[0] = board.en_passant_square < 0 ? -1 : 
      canon(board.en_passant_square);
    const int prior_repetition_count = (int) s.repetition_count - 1;
    repetition_count_out[0] = prior_repetition_count > 2 
      ? 2 : prior_repetition_count;
    halfmove_clock_out[0] = s.halfmove_clock;

    const int a_offset = s.actions_offset, a_n = s.num_actions;
    for (int i = 0; i < a_n; i++) {
      const Move move = actions_[a_offset + i].move;
      uint8_t* row = moves_out + (i << 2);
      row[0] = canon(move.from());
      row[1] = canon(move.to());
      row[2] = move.flag() == MoveFlag::PROMOTION 
        ? 2 + move.promo() : move.flag();
      row[3] = 1 + (uint8_t) ((board.mailbox[move.from()] - 1) % 6);
    }
    num_moves_out[0] = a_n;
    return a_n;
  }

private:
  int add_state_node(
    const Board& board, 
    int parent, 
    uint8_t halfmove_clock, 
    uint8_t repetition_count
  ) {
    int s_idx = states_.alloc();
    State& s = states_[s_idx];
    s.board = board;
    s.parent_state = parent;
    s.halfmove_clock = halfmove_clock;
    s.repetition_count = repetition_count;
    s.history_hash = parent < 0 ? history_hash_
      : halfmove_clock == 0 ? history_entry(board.hash, 1)
      : states_[parent].history_hash ^ history_entry(board.hash, repetition_count - 1)
                                    ^ history_entry(board.hash, repetition_count);

    MoveList movelist; 
    get_moves(board, movelist);
    s.num_actions = movelist.n;
    s.actions_offset = actions_.alloc(movelist.n);
    for (int i = 0; i < movelist.n; i++)
      actions_[s.actions_offset + i] = { s_idx, -1, movelist.moves[i] };
    if (movelist.n == 0) {
      s.result = ::in_check(board, board.to_move)
        ? GameResult::CHECKMATE : GameResult::STALEMATE;
    } else if (halfmove_clock >= 100)
      s.result = GameResult::DRAW_OOM;
    else if (repetition_count >= 3)
      s.result = GameResult::DRAW_REPETITION;
    else if (is_insufficient_material(board))
      s.result = GameResult::DRAW_INSUFFICIENT;
    else
      s.result = GameResult::ONGOING;
    return s_idx;
  }

  static bool is_insufficient_material(const Board& board) {
    Bitboard heavy = board.pieces[0][PieceType::PAWN] | board.pieces[1][PieceType::PAWN]
      | board.pieces[0][PieceType::ROOK] | board.pieces[1][PieceType::ROOK]
      | board.pieces[0][PieceType::QUEEN] | board.pieces[1][PieceType::QUEEN];
    if (heavy) return false;
    Bitboard knights = board.pieces[0][PieceType::KNIGHT] | board.pieces[1][PieceType::KNIGHT];
    Bitboard bishops = board.pieces[0][PieceType::BISHOP] | board.pieces[1][PieceType::BISHOP];
    if (!knights) {
      constexpr Bitboard LIGHT = 0x55AA55AA55AA55AAULL;
      return !bishops || !(bishops & LIGHT) || !(bishops & ~LIGHT);
    }
    return !bishops && __builtin_popcountll(knights) == 1;
  }

  static bool reset_halfmove_clock(const Board& board, Move move) {
    bool pawn = ((board.mailbox[move.from()] - 1) % 6 == PieceType::PAWN);
    bool capture = (board.mailbox[move.to()] != 0) 
      || (move.flag() == MoveFlag::ENPASSANT);
    return pawn || capture;
  }

  uint8_t repetition_count_base(uint64_t hash) {
    auto res = seen_.find(hash);
    return res == seen_.end() ? 0 : res->second;
  }
  uint8_t repetition_count_simulated(uint64_t hash, int sim_state) {
    uint8_t count = repetition_count_base(hash) + 1;
    for (int s = sim_state; 
      s >= 0 && states_[s].parent_state >= 0;
      s = states_[s].parent_state
    )
      if (states_[s].board.hash == hash) count++;
    return count;
  }

  // Order-independent fingerprint of position occurrence counts since the
  // last pawn move/capture. Earlier positions cannot recur after either.
  static uint64_t history_entry(uint64_t hash, int count) {
    if (!count) return 0;
    uint64_t x = hash + uint64_t(count) * 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
  }
  uint64_t history_hash_ = 0;
  Board root_board_;
  std::unordered_map<uint64_t,int> seen_;
  int halfmove_clock_ = 0;
  Arena<State> states_;
  Arena<Action> actions_;
};

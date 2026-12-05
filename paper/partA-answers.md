# HW7 Part A — How many states and actions?

Conceptual questions first, then the four games, then the comparison table.

## 0. States, actions, rewards, termination (Blackjack)

- **State.** What the player sees when a choice is required: (player sum, dealer's showing card, usable-ace flag).
- **Actions.** 0 = stick (stop), 1 = hit (draw one card).
- **Reward.** +1 win, -1 loss, 0 draw. A hit that does not end the game gives reward 0.
- **Termination.** The game ends when the player sticks (then the dealer draws to at least 17 and the result is scored) or when the player busts (sum above 21).
- **Why the usable-ace flag is part of the state.** Take sum 18 with a usable ace (ace + 7) and sum 18 without one (10 + 8). With the ace, hitting a ten gives 18 + 10 - 10 = 18 (the ace drops from 11 to 1), so there is no bust. Without it, any card above 3 busts. Same sum, different risk and different best action, so the two situations must not share one table entry.

## 1. Blackjack (decision observations only)

Observation = (player sum, dealer showing, usable ace).

- Player sums 12-21: 21 - 12 + 1 = **10** values. Dealer showing 1-10: **10** values. Usable ace yes/no: **2** values.
  Table entries = 10 x 10 x 2 = **200** (exact for this restricted representation).
- Action labels: **2** (stick = 0, hit = 1). Q-table entries = 200 x 2 = **400**.
- The count does **not** include decision observations with sums below 12 (with sum 11 or less a hit can never bust, so they were left out) and does **not** include the terminal marker. It counts only part of the observation space, and an observation is not the full environment state: the dealer's hidden card and the game phase are not in it. So it is not the size of the environment's whole state space.
- Two different card situations, same observation (18, 6, no ace):
  1. Player 10 + 8, dealer shows 6 with hidden 10 (dealer total 16).
  2. Player 9 + 9, dealer shows 6 with hidden 5 (dealer total 11).
  The player sees the same thing, yet the dealer's real hand and the likely outcome differ. The learner must not receive the hidden card: a real player cannot see it, so a policy that used it would be cheating and would not transfer to real play, and the state space would grow for no valid reason.

## 2. Durak (2 players, 36 cards, 6-A, non-transfer)

Elementary move = play one card, pick up (when defending), or end the attack (when permitted).

- **Hands before any card is exposed.** Unordered 6-card hands from 36 cards: C(36,6) = 36!/(6! 30!) = **1,947,792**. Order is ignored because holding the same six cards in a different order is the same hand (a hand is a set). A hand alone is **not** enough to describe a game state: the trump, the stock, the table, the discard pile, the opponent's hand, the phase and whose turn it is are also needed.
- **Candidate opponent hands.** Known cards: my 6 + 1 exposed trump = 7. Unknown: 36 - 7 = 29. Candidates: C(29,6) = **475,020**. This is still not the number of full hidden states, because the remaining stock is an ordered pile: the 23 other unseen cards can be arranged in 23! orders (about 2.6 x 10^22), and the order decides future draws.
- **Legal opening actions** on an empty table with six distinct cards: the attacker must play one card, so **6** (ending the attack is not allowed on an empty table).
- **Concrete defense.** Trump = hearts, attack 10♣, hand 6♣, 9♣, A♣, 7♥, Q♥, 8♠.
  - Same suit and higher than 10♣: A♣ (6♣ and 9♣ are lower) -> legal.
  - Trump against a non-trump attack: 7♥ and Q♥ -> legal.
  - 8♠: wrong suit, not a trump -> illegal.
  - Plus the pick-up option.
  Legal actions: A♣, 7♥, Q♥, pick up = **4**.
- **Full simulator state vs observation.**
  Simulator stores: both hands, the attack/defense pairs on the table, the trump suit (and the trump card at the bottom of the stock), the ordered stock, the discard pile, the phase (attacking / defending / throwing in) and who is attacker, defender and to move.
  Player observes: own hand, table pairs, trump card, stock size, discard pile (public), opponent's hand size, phase and turn.
  The same visible table can hide different opponent hands and different stock orders, so the legal replies and future outcomes can differ.
- No single number for all reachable Durak states is given; the counts above are components.

## 3. Tic-tac-toe

- **All encodings:** each of 9 squares is empty, X or O: 3^9 = **19,683**. This is **not** the exact number of legally reachable positions. Reasons: (1) in a legal game X moves first and they alternate, so #X = #O or #X = #O + 1, which already removes boards such as nine X's (6,046 of the 19,683 satisfy this); (2) play stops at the first win, so boards with moves after a win, or with two winning lines for different players, never occur. An exhaustive check of legal play gives **5,478** reachable positions (including the empty board and finished games).
- **Action labels:** **9** (one per square).
- Position X O X / . O . / . . . : X has 2, O has 2, equal counts -> **X to move**. Legal placements: (2,1), (2,3), (3,1), (3,2), (3,3) -> **5** (row, column). (O threatens column 2 through (3,2).)
- **Can the board determine the turn?** Yes: #X = #O means X moves, #X = #O + 1 means O moves. So multiplying every board encoding by two (39,366) does **not** count legal states; it only gives an encoding count, because the turn is already a function of the board.

## 4. Nim (piles 2, 3, 4)

- **Pile configurations:** (0..2) x (0..3) x (0..4) = 3 x 4 x 5 = **60**. With the player to move (two players): 60 x 2 = **120**. This is an encoding count, not a reachability count: from the fixed start (2,3,4) with a fixed first player, many pairs are unreachable, e.g. (2,3,4) with the second player to move, or (2,3,3) with the first player to move (it is reachable only after one move, i.e. with the second player to move).
- **Actions as (pile, number removed):**
  - (2,3,4): pile 1: 1 or 2; pile 2: 1, 2, 3; pile 3: 1, 2, 3, 4 -> 2 + 3 + 4 = **9** actions.
  - (0,1,2): (pile 2, 1), (pile 3, 1), (pile 3, 2) -> **3** actions.
  - (0,0,0) terminal: **0** actions.
- **Why "choose a pile" is incomplete:** the number of stones removed changes the next position; (pile 3, 1) and (pile 3, 4) lead to different positions.
- **Unlabeled piles:** positions that differ only by swapping piles become the same, so configurations are counted as sorted triples a <= b <= c within the starting limits: **28** instead of 60, and equivalent moves (removing the same amount from equal piles) merge into one action. Players then cannot refer to "pile 2" at all, only to a pile size.
- Label count: 9 labels (pile-specific ranges 2 + 3 + 4); a uniform 3 x 4 grid would give 12 labels as an upper bound.

## Comparison table

| Game | Representation | State-count formula | Type of count | Action representation | Legal actions in the example | Hidden information |
| --- | --- | --- | --- | --- | --- | --- |
| Blackjack | (sum 12-21, dealer 1-10, usable ace) | 10 x 10 x 2 = 200 (x 2 actions = 400 Q entries) | Exact for this restricted table; counts only part of the environment | 2 labels: stick, hit | 2 at any decision observation | Dealer's hidden card |
| Durak | One 6-card hand (component only) | C(36,6) = 1,947,792; opponent hands C(29,6) = 475,020 | Counts of only part of the state (not all states) | Play one card, pick up, end attack | 6 openings; 4 in the defense example | Opponent's hand and stock order |
| Tic-tac-toe | Board of 9 squares (empty/X/O) | 3^9 = 19,683 | Upper bound on legal positions; exact reachable = 5,478 | 9 labels (squares) | 5 in the example | None (full information) |
| Nim (2,3,4) | Pile counts + player to move | 3 x 4 x 5 = 60; x 2 = 120 | Encoding count (upper bound on reachable) | (pile, number removed): 9 labels | 9 at (2,3,4); 3 at (0,1,2); 0 at terminal | None (full information) |

**Which games need an especially large Q-table?** Durak by far: hands, table, trump, discard and hidden information multiply together, and a Q-table also multiplies by the actions. Tic-tac-toe (5,478 x 9) and Nim (at most 120 x 9) are small, and the restricted Blackjack table (400) is tiny.

**Why a count of action labels need not equal the number of legal actions now:** the labels are the whole vocabulary of moves (all 9 squares, all 36 cards, all (pile, number) pairs); in a given position only some of them are allowed (occupied squares, cards not in hand, piles with too few stones are illegal), so the legal count depends on the position.

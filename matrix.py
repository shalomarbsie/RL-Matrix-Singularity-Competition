import numpy as np
import random
import copy

class MatrixEnvironment:
    def __init__(self, number_pool, seed_board=None):
        self.size = 4
        self.number_pool = number_pool
        self.history = []
        
        if seed_board is not None:
            self.board = copy.deepcopy(seed_board)
        else:
            self.board = np.zeros((self.size, self.size))
            self._initialize_random_cells(2)

    def _initialize_random_cells(self, count):
        filled = 0
        while filled < count:
            r, c = random.randint(0, 3), random.randint(0, 3)
            if self.board[r, c] == 0:
                self.board[r, c] = random.choice(self.number_pool)
                filled += 1

    def get_determinant(self):
        return np.linalg.det(self.board)

    def is_singular(self):
        return np.isclose(self.get_determinant(), 0)

    def has_zero_row(self):
        return any(np.all(self.board[i, :] == 0) for i in range(self.size))

    def make_move(self, r, c, val):
        self.history.append(copy.deepcopy(self.board))
        self.board[r, c] = val

    def undo_move(self):
        if self.history:
            self.board = self.history.pop()

    def get_available_actions(self):
        return [(r, c) for r in range(4) for c in range(4) if self.board[r, c] == 0]

class QLearningAgent:
    def __init__(self, alpha=0.1, gamma=0.9, epsilon=0.2):
        self.q_table = {}
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon

    def get_state_key(self, board):
        return str(board.reshape(-1))

    def choose_action(self, env, pool):
        state = self.get_state_key(env.board)
        actions = env.get_available_actions()
        
        if random.random() < self.epsilon:
            return random.choice(actions), random.choice(pool)
        
        best_move = None
        max_q = -float('inf')
        
        for r, c in actions:
            for v in pool:
                q = self.q_table.get((state, (r, c, v)), 0)
                if q > max_q:
                    max_q = q
                    best_move = ((r, c), v)
        
        if best_move is None:
            return random.choice(actions), random.choice(pool)
        return best_move

    def update_q(self, s, a, r, s_next, next_actions, pool):
        current_q = self.q_table.get((s, a), 0)
        
        max_next_q = 0
        if next_actions:
            max_next_q = max([self.get_q(s_next, (m, v)) for m in next_actions for v in pool], default=0)
        
        self.q_table[(s, a)] = current_q + self.alpha * (r + self.gamma * max_next_q - current_q)

    def get_q(self, state, action_tuple):
        return self.q_table.get((state, action_tuple), 0)

def run_heuristic_strategy(env, pool):
    while len(env.get_available_actions()) > 0 and not env.is_singular():
        best_det = float('inf')
        best_move = None
        
        for (r, c) in env.get_available_actions():
            for v in pool:
                env.make_move(r, c, v)
                if not env.has_zero_row():
                    det = abs(env.get_determinant())
                    if det < best_det:
                        best_det = det
                        best_move = (r, c, v)
                env.undo_move()
        
        if best_move:
            env.make_move(*best_move)
        else:
            break # No valid moves without causing zero rows
    return abs(env.get_determinant())

def run_agent_strategy(agent, seed_board, pool):
    env = MatrixEnvironment(pool, seed_board=seed_board)
    # Set epsilon to 0 to ensure the agent uses its learned knowledge (Exploitation)
    # rather than guessing (Exploration).
    while len(env.get_available_actions()) > 0 and not env.is_singular():
        (r, c), v = agent.choose_action(env, pool) 
        env.make_move(r, c, v)
        if env.has_zero_row():
            env.undo_move() # Traceback if it violates rank constraint
    return abs(env.get_determinant())

def run_competition(agent, number_pool, num_trials=20):
    print(f"\n--- Starting Competition: {num_trials} Trials ---")
    results_rl = []
    results_heur = []
    rl_wins = 0
    heur_wins = 0

    for i in range(num_trials):
        # Create a unique seed board
        seed_env = MatrixEnvironment(number_pool)
        initial_board = seed_env.board
        
        # Run RL Agent
        agent_env = MatrixEnvironment(number_pool, seed_board=initial_board)
        
        # Force the agent into "Exploitation Mode"
        original_epsilon = agent.epsilon
        agent.epsilon = 0 
        det_rl = run_agent_strategy(agent, initial_board, number_pool)
        agent.epsilon = original_epsilon
        
        # Run Heuristic
        heur_env = MatrixEnvironment(number_pool, seed_board=initial_board)
        det_heur = run_heuristic_strategy(heur_env, number_pool)
        
        # Record and Compare
        results_rl.append(det_rl)
        results_heur.append(det_heur)
        
        winner = "DRAW"
        if det_rl < det_heur:
            rl_wins += 1
            winner = "RL AGENT"
        elif det_heur < det_rl:
            heur_wins += 1
            winner = "HEURISTIC"
            
        print(f"Trial {i+1:02d}: RL Det: {det_rl:.4f} | Heur Det: {det_heur:.4f} | Winner: {winner}")

    # Final Summary
    print("\n" + "="*40)
    print("FINAL STATISTICAL SUMMARY")
    print("="*40)
    print(f"Total Trials: {num_trials}")
    print(f"RL Agent Wins: {rl_wins}")
    print(f"Heuristic Wins: {heur_wins}")
    print(f"Draws: {num_trials - (rl_wins + heur_wins)}")
    print(f"Avg RL Determinant: {np.mean(results_rl):.6f}")
    print(f"Avg Heur Determinant: {np.mean(results_heur):.6f}")
    print("="*40)

if __name__ == "__main__":
    number_pool = [1, 2, 3, 5, 7, 9]
    agent = QLearningAgent(alpha=0.1, gamma=0.95, epsilon=0.3)
    
    # Training
    print("Training RL Agent... please wait.")
    for episode in range(5000):
        env = MatrixEnvironment(number_pool)
        while len(env.get_available_actions()) > 0 and not env.is_singular():
            state = agent.get_state_key(env.board)
            (r,c), v = agent.choose_action(env, number_pool)
            env.make_move(r, c, v)
            
            if env.has_zero_row():
                reward = -20
                env.undo_move()
            else:
                det = abs(env.get_determinant())
                reward = 1.0 / (det + 0.1)
            
            agent.update_q(state, (r,c,v), reward, agent.get_state_key(env.board), 
                           env.get_available_actions(), number_pool)
    
    # 2. Evaluation
    run_competition(agent, number_pool, num_trials=20)
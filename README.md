# RL Matrix Singularity Competition

A Reinforcement Learning project implementing a 4x4 matrix-based game. The goal is to reach a singular matrix (determinant ≈ 0) using a specific pool of numbers, avoiding rank deficiency and entries of zero.

## Project Structure
- `MatrixEnvironment`: Handles the 4x4 grid logic, physics of the determinant, and the traceback (undo) mechanism.
- `QLearningAgent`: A model-free agent that learns to minimize the determinant through trial and error.
- `HeuristicModel`: A greedy baseline that calculates the best move using immediate mathematical look-ahead.

## Dependencies
To keep the project lightweight, the only external dependency is NumPy.
- `numpy` (for determinant and matrix rank calculations)

## How to Run
1. Ensure you have Python 3.x installed.
2. Install the required library:
   ```bash
   pip install numpy
   ```
3. Run the main program
   ```bash
   python matrix.py
   ```

## Program Flow
1. **Training Phase:** The RL agent plays 5,000 episodes against the environment to build its Q-table.
2. **Competition Phase:** The program generates 20 unique "seed" matrices. Both the trained RL agent and the Heuristic model attempt to solve the same 20 boards.
3. **Statistical Summary:** The program outputs a comparison of determinants and win/draw/loss rates.
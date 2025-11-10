import numpy as np
import random
from typing import Dict, Any, List
import time
from dataclasses import dataclass
from enum import Enum
from itertools import permutations

class ActionSpace:
    def __init__(self, n):
        self.n = n

    def sample(self):
        return random.randint(0, self.n - 1)


class ObservationSpace:
    def __init__(self, shape):
        self.shape = shape


class RLEnvironment:
    """Base environment class to replace Gym"""

    def __init__(self):
        self.action_space = None
        self.observation_space = None

    def reset(self):
        raise NotImplementedError

    def step(self, action):
        raise NotImplementedError


class SingleMachineTardinessEnv(RLEnvironment):
    def __init__(self, processing_times, due_dates, weights):
        super().__init__()
        self.processing_times = processing_times
        self.due_dates = due_dates
        self.weights = weights
        self.n_jobs = len(processing_times)

        self.action_space = ActionSpace(self.n_jobs)
        self.observation_space = ObservationSpace((self.n_jobs,))

        self.reset()

    def reset(self):
        self.scheduled = [False] * self.n_jobs
        self.current_time = 0
        self.total_tardiness = 0
        self.completion_times = []
        self.tardiness_values = []
        return self._get_state()

    def _get_state(self):
        return np.array(self.scheduled, dtype=np.int32)

    def step(self, action):
        if self.scheduled[action]:
            return self._get_state(), -1000, True, {}

        # Schedule the job
        self.scheduled[action] = True
        completion_time = self.current_time + self.processing_times[action]
        tardiness = max(0, completion_time - self.due_dates[action])
        weighted_tardiness = self.weights[action] * tardiness
        self.total_tardiness += weighted_tardiness

        self.completion_times.append(completion_time)
        self.tardiness_values.append(tardiness)
        self.current_time = completion_time

        # Reward is negative tardiness (we want to minimize tardiness)
        reward = -weighted_tardiness

        done = all(self.scheduled)

        info = {
            'completion_times': self.completion_times.copy(),
            'tardiness_values': self.tardiness_values.copy(),
            'total_tardiness': self.total_tardiness  # ADDED: Track total tardiness
        }

        return self._get_state(), reward, done, info


class ParallelMachineMakespanEnv(RLEnvironment):
    def __init__(self, processing_times, num_machines):
        super().__init__()
        self.processing_times = processing_times
        self.num_machines = num_machines
        self.n_jobs = len(processing_times)

        self.action_space = ActionSpace(self.num_machines)
        self.observation_space = ObservationSpace((self.n_jobs + self.num_machines,))  # Jobs + machine times

        self.reset()

    def reset(self):
        self.scheduled = [False] * self.n_jobs
        self.machine_times = [0] * self.num_machines
        self.remaining_jobs = list(range(self.n_jobs))
        return self._get_state()

    def _get_state(self):
        # Combine scheduled status and machine times
        return np.concatenate([
            np.array(self.scheduled, dtype=np.float32),
            np.array(self.machine_times, dtype=np.float32) / max(1, max(self.machine_times))
        ])

    def step(self, action):
        if not self.remaining_jobs:
            return self._get_state(), 0, True, {}

        # Schedule the next job to the chosen machine
        job = self.remaining_jobs.pop(0)
        self.scheduled[job] = True
        machine = action

        # Ensure machine index is valid
        if machine >= self.num_machines:
            machine = machine % self.num_machines

        self.machine_times[machine] += self.processing_times[job]

        makespan = max(self.machine_times)
        reward = -makespan  # Negative makespan as reward

        done = len(self.remaining_jobs) == 0

        info = {
            'machine_times': self.machine_times.copy(),
            'scheduled_job': job,
            'makespan': makespan
        }

        return self._get_state(), reward, done, info


class FlowShopEnv(RLEnvironment):
    def __init__(self, processing_matrix):
        super().__init__()
        self.processing_matrix = processing_matrix
        self.n_jobs = len(processing_matrix)
        self.n_machines = len(processing_matrix[0])

        self.action_space = ActionSpace(self.n_jobs)
        self.observation_space = ObservationSpace((self.n_jobs,))

        self.reset()

    def reset(self):
        self.scheduled = [False] * self.n_jobs
        self.machine_times = [0] * self.n_machines
        self.job_completion_times = []
        return self._get_state()

    def _get_state(self):
        return np.array(self.scheduled, dtype=np.int32)

    def step(self, action):
        if self.scheduled[action]:
            return self._get_state(), -1000, True, {}

        self.scheduled[action] = True

        # Calculate completion times for this job on all machines
        completion_times = [0] * self.n_machines
        for machine in range(self.n_machines):
            if machine == 0:
                start_time = self.machine_times[machine]
            else:
                start_time = max(completion_times[machine - 1], self.machine_times[machine])

            completion_times[machine] = start_time + self.processing_matrix[action][machine]

        # Update machine times
        for machine in range(self.n_machines):
            self.machine_times[machine] = completion_times[machine]

        self.job_completion_times.append(completion_times[-1])
        makespan = max(completion_times)
        reward = -makespan

        done = all(self.scheduled)

        return self._get_state(), reward, done, {
            'makespan': makespan,
            'completion_times': self.job_completion_times.copy()
        }


class InventoryEnv(RLEnvironment):
    def __init__(self, demand, holding_cost, ordering_cost, shortage_cost=0, initial_inventory=0):
        super().__init__()
        self.demand = demand
        self.holding_cost = holding_cost
        self.ordering_cost = ordering_cost
        self.shortage_cost = shortage_cost
        self.initial_inventory = initial_inventory
        self.n_periods = len(demand)

        # Action space: order quantity (discretized)
        self.action_space = ActionSpace(101)  # 0 to 100 units
        self.observation_space = ObservationSpace((2,))  # (inventory_level, period)

        self.reset()

    def reset(self):
        self.period = 0
        self.inventory = self.initial_inventory
        self.total_cost = 0
        return self._get_state()

    def _get_state(self):
        return np.array([self.inventory, self.period])

    def step(self, action):
        order_quantity = action
        demand_this_period = self.demand[self.period]

        # Calculate costs
        ordering_cost = self.ordering_cost if order_quantity > 0 else 0

        # Update inventory
        self.inventory += order_quantity - demand_this_period

        holding_cost = max(0, self.inventory) * self.holding_cost
        shortage_cost = max(0, -self.inventory) * self.shortage_cost

        period_cost = ordering_cost + holding_cost + shortage_cost
        self.total_cost += period_cost

        self.period += 1

        reward = -period_cost
        done = self.period >= self.n_periods

        return self._get_state(), reward, done, {
            'period_cost': period_cost,
            'total_cost': self.total_cost,
            'inventory_level': self.inventory
        }


class QLearningAgent:
    def __init__(self, env, learning_rate=0.1, discount_factor=0.9, exploration_rate=1.0):
        self.env = env
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.exploration_rate = exploration_rate
        self.exploration_decay = 0.995
        self.min_exploration_rate = 0.01

        # Initialize Q-table with better state size calculation
        state_size = 2 ** env.observation_space.shape[0] if hasattr(env.observation_space, 'shape') else 1000
        self.q_table = np.zeros((state_size, env.action_space.n))
        # Initialize with small random values to break symmetry
        self.q_table += np.random.normal(0, 0.01, self.q_table.shape)

    def train(self, episodes):
        learning_curve = []
        best_reward = -float('inf')

        for episode in range(episodes):
            state = self.env.reset()
            state_idx = self._state_to_index(state)
            total_reward = 0
            done = False

            while not done:
                # Choose action with valid action checking
                if random.uniform(0, 1) < self.exploration_rate:
                    action = self._get_valid_action(state)
                else:
                    action = self._get_best_valid_action(state, state_idx)

                # Take action
                next_state, reward, done, info = self.env.step(action)
                next_state_idx = self._state_to_index(next_state)

                # Update Q-table
                best_next_action = self._get_best_valid_action(next_state, next_state_idx)
                td_target = reward + self.discount_factor * self.q_table[next_state_idx][best_next_action]
                td_error = td_target - self.q_table[state_idx][action]
                self.q_table[state_idx][action] += self.learning_rate * td_error

                total_reward += reward
                state = next_state
                state_idx = next_state_idx

            # Decay exploration rate
            self.exploration_rate = max(self.min_exploration_rate,
                                        self.exploration_rate * self.exploration_decay)

            learning_curve.append(total_reward)

            # Track best reward
            if total_reward > best_reward:
                best_reward = total_reward
                best_episode = episode

            if episode % 100 == 0:
                print(f"Episode {episode}, Total Reward: {total_reward:.2f}, Exploration: {self.exploration_rate:.3f}")

        print(f"Best reward: {best_reward:.2f} at episode {best_episode}")
        return learning_curve

    def get_best_action(self, state):
        state_idx = self._state_to_index(state)
        return self._get_best_valid_action(state, state_idx)

    def _get_valid_action(self, state):
        """Get a random valid action"""
        if isinstance(state, np.ndarray) and state.dtype in [np.int32, bool]:
            # For scheduling problems, find unscheduled jobs
            valid_actions = [i for i, scheduled in enumerate(state) if not scheduled]
            if valid_actions:
                # For parallel machines, we need to return machine index, not job index
                # But the action space is machines, so we can return any machine
                return random.randint(0, self.env.action_space.n - 1)
        # Fallback to random action
        return self.env.action_space.sample()

    def _get_best_valid_action(self, state, state_idx):
        """Get the best valid action from Q-table"""
        if isinstance(state, np.ndarray) and state.dtype in [np.int32, bool]:
            # For parallel machines, all machines are valid actions
            # We just need to ensure there are still jobs to schedule
            if all(state):  # All jobs scheduled
                return self.env.action_space.sample()

            # Return best machine action
            return np.argmax(self.q_table[state_idx])
        else:
            # For other problems, use standard approach
            return np.argmax(self.q_table[state_idx])

    def _state_to_index(self, state):
        if isinstance(state, (int, np.integer)):
            return state % len(self.q_table)
        elif isinstance(state, np.ndarray):
            # Convert state array to integer index
            if state.dtype == bool or state.dtype == np.int32:
                # For binary states - convert to integer
                state_int = 0
                for i, val in enumerate(state):
                    if val:
                        state_int += 2 ** i
                return state_int % len(self.q_table)
            else:
                # For continuous states
                return int(np.sum(np.abs(state))) % len(self.q_table)
        else:
            return hash(str(state)) % len(self.q_table)


class RLAgents:
    def __init__(self):
        self.episodes = 1000  # Increased for better learning

    def solve_single_machine_tardiness(self, problem_data: Dict[str, Any]) -> Dict[str, Any]:
        """Solve single machine total tardiness problem using Q-learning"""

        processing_times = problem_data['processing_times']
        due_dates = problem_data['due_dates']
        weights = problem_data.get('weights', [1] * len(processing_times))

        print(f"Training RL agent for single-machine tardiness...")
        print(f"Jobs: {len(processing_times)}, Processing times: {processing_times}")
        print(f"Due dates: {due_dates}, Weights: {weights}")

        env = SingleMachineTardinessEnv(processing_times, due_dates, weights)
        agent = QLearningAgent(env)

        # Train the agent
        learning_curve = agent.train(self.episodes)

        # Get optimal solution
        state = env.reset()
        sequence = []

        for step in range(len(processing_times)):
            action = agent.get_best_action(state)
            next_state, reward, done, info = env.step(action)
            sequence.append(action)
            state = next_state
            if done:
                break

        # Calculate actual tardiness for verification
        actual_tardiness = self._calculate_actual_tardiness(sequence, processing_times, due_dates, weights)

        print(f"RL optimal sequence (0-indexed): {sequence}")
        print(f"RL optimal sequence (1-indexed): {[x + 1 for x in sequence]}")
        print(f"RL total tardiness: {actual_tardiness}")

        # BRUTE FORCE VERIFICATION - ADD THIS BLOCK
        if len(processing_times) <= 8:  # Only for small problems
            print("\n--- BRUTE FORCE VERIFICATION ---")
            optimal_seq, optimal_tardiness = self._find_optimal_sequence_bruteforce(
                processing_times, due_dates, weights
            )
            print(f"True optimal sequence (0-indexed): {optimal_seq}")
            print(f"True optimal sequence (1-indexed): {[x + 1 for x in optimal_seq]}")
            print(f"True optimal tardiness: {optimal_tardiness}")

            # Compare RL result with true optimal
            if actual_tardiness == optimal_tardiness:
                print("✅ RL found the TRUE OPTIMAL solution!")
            else:
                print(f"❌ RL found suboptimal solution (gap: {actual_tardiness - optimal_tardiness})")
            print("--- END VERIFICATION ---\n")
        else:
            print("Problem too large for brute force verification")

        # Generate Gantt chart data
        gantt_data = self._generate_single_machine_gantt(sequence, processing_times, due_dates)

        return {
            'objective_value': actual_tardiness,
            'solution': {
                'optimal_sequence': sequence,
                'job_sequence': [x + 1 for x in sequence],
                'completion_times': info.get('completion_times', []),
                'tardiness_values': info.get('tardiness_values', []),
                'total_tardiness': actual_tardiness
            },
            'learning_curve': learning_curve,
            'gantt_data': gantt_data
        }

    def _find_optimal_sequence_bruteforce(self, processing_times, due_dates, weights):
        """Brute force check to find true optimal sequence (for verification)"""
        from itertools import permutations
        best_sequence = None
        best_tardiness = float('inf')

        all_sequences = list(permutations(range(len(processing_times))))
        print(f"Checking {len(all_sequences)} possible sequences...")

        for i, seq in enumerate(all_sequences):
            tardiness = self._calculate_actual_tardiness(seq, processing_times, due_dates, weights)
            if tardiness < best_tardiness:
                best_tardiness = tardiness
                best_sequence = seq

            # Print progress for large problems
            if len(all_sequences) > 1000 and (i + 1) % 1000 == 0:
                print(f"Checked {i + 1}/{len(all_sequences)} sequences...")

        return list(best_sequence), best_tardiness

    def _calculate_actual_tardiness(self, sequence, processing_times, due_dates, weights):
        """Calculate actual weighted tardiness for a given sequence"""
        current_time = 0
        total_weighted_tardiness = 0

        for job in sequence:
            completion_time = current_time + processing_times[job]
            tardiness = max(0, completion_time - due_dates[job])
            weighted_tardiness = weights[job] * tardiness
            total_weighted_tardiness += weighted_tardiness
            current_time = completion_time

        return total_weighted_tardiness

    def solve_parallel_machine_makespan(self, problem_data: Dict[str, Any]) -> Dict[str, Any]:
        """Solve parallel machine makespan problem"""

        processing_times = problem_data['processing_times']
        num_machines = problem_data['machines']

        print(f"Training RL agent for parallel-machine makespan...")
        print(f"Jobs: {len(processing_times)}, Machines: {num_machines}")
        print(f"Processing times: {processing_times}")

        env = ParallelMachineMakespanEnv(processing_times, num_machines)
        agent = QLearningAgent(env)

        learning_curve = agent.train(self.episodes)

        # Get optimal schedule - FIXED: Use proper step-by-step execution
        state = env.reset()
        schedule = {i: [] for i in range(num_machines)}

        # FIXED: Schedule all jobs one by one
        for job in range(len(processing_times)):
            action = agent.get_best_action(state)
            next_state, reward, done, info = env.step(action)

            machine = action
            scheduled_job = info.get('last_scheduled_job', job)  # Use the job that was actually scheduled
            schedule[machine].append(scheduled_job)
            state = next_state

        # Calculate makespan
        machine_times = []
        for machine in range(num_machines):
            total_time = sum(processing_times[job] for job in schedule[machine])
            machine_times.append(total_time)

        makespan = max(machine_times) if machine_times else 0

        print(f"Optimal schedule: {schedule}")
        print(f"Machine times: {machine_times}")
        print(f"Makespan: {makespan}")

        gantt_data = self._generate_parallel_machine_gantt(schedule, processing_times)

        return {
            'objective_value': makespan,
            'solution': {
                'schedule': schedule,
                'machine_completion_times': machine_times,
                'makespan': makespan
            },
            'learning_curve': learning_curve,
            'gantt_data': gantt_data
        }

    def solve_flow_shop_sequencing(self, problem_data: Dict[str, Any]) -> Dict[str, Any]:
        """Solve flow shop sequencing problem"""

        processing_matrix = problem_data['processing_matrix']
        num_jobs = problem_data['jobs']
        num_machines = problem_data['machines']

        env = FlowShopEnv(processing_matrix)
        agent = QLearningAgent(env)

        learning_curve = agent.train(self.episodes)

        state = env.reset()
        sequence = []

        for step in range(num_jobs):
            action = agent.get_best_action(state)
            next_state, reward, done, info = env.step(action)
            sequence.append(action)
            state = next_state

        makespan = info.get('makespan', 0)
        gantt_data = self._generate_flow_shop_gantt(sequence, processing_matrix)

        return {
            'objective_value': makespan,
            'solution': {
                'optimal_sequence': sequence,
                'makespan': makespan
            },
            'learning_curve': learning_curve,
            'gantt_data': gantt_data
        }

    def solve_inventory_management(self, problem_data: Dict[str, Any]) -> Dict[str, Any]:
        """Solve inventory management problem"""

        demand = problem_data['demand']
        holding_cost = problem_data['holding_cost']
        ordering_cost = problem_data['ordering_cost']
        shortage_cost = problem_data.get('shortage_cost', 0)
        initial_inventory = problem_data.get('initial_inventory', 0)

        env = InventoryEnv(demand, holding_cost, ordering_cost, shortage_cost, initial_inventory)
        agent = QLearningAgent(env)

        learning_curve = agent.train(self.episodes)

        state = env.reset()
        policy = []
        total_cost = 0

        for period in range(len(demand)):
            action = agent.get_best_action(state)
            next_state, reward, done, info = env.step(action)
            policy.append({
                'period': period + 1,
                'order_quantity': action,
                'inventory_level': state[0],
                'cost': -reward
            })
            total_cost += -reward
            state = next_state

        return {
            'objective_value': total_cost,
            'solution': {
                'policy': policy,
                'total_cost': total_cost
            },
            'learning_curve': learning_curve
        }

    def solve_resource_allocation(self, problem_data: Dict[str, Any]) -> Dict[str, Any]:
        """Solve resource allocation problem"""
        return {
            'objective_value': 0,
            'solution': {'note': 'Resource allocation solver to be implemented'},
            'learning_curve': []
        }

    def _generate_single_machine_gantt(self, sequence, processing_times, due_dates):
        """Generate Gantt chart data for single machine with distinct colors"""
        gantt_data = []
        current_time = 0

        colors = [
            '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
            '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf'
        ]

        for job in sequence:
            completion_time = current_time + processing_times[job]
            color = colors[job % len(colors)]
            gantt_data.append({
                'task': f'Job {job + 1}',
                'start': current_time,
                'duration': processing_times[job],
                'resource': 'Machine 1',
                'due_date': due_dates[job],
                'color': 'red' if completion_time > due_dates[job] else color
            })
            current_time = completion_time

        return gantt_data

    def _generate_parallel_machine_gantt(self, best_schedule, processing_times, machines):
        """
        Generate Gantt chart data for parallel-machine scheduling results.
        best_schedule: dict mapping machine -> list of (job_id, start_time)
        processing_times: list of job processing times
        machines: int, number of machines
        """
        gantt_data = []
        colors = [
            "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
            "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"
        ]

        # Iterate through each machine
        for m_id in range(machines):
            machine_name = f"Machine {m_id + 1}"

            # Retrieve jobs scheduled on this machine
            if m_id not in best_schedule:
                continue

            for idx, (job_id, start_time) in enumerate(best_schedule[m_id]):
                duration = processing_times[job_id]
                gantt_data.append({
                    "task": f"Job {job_id + 1}",
                    "start": float(start_time),
                    "duration": float(duration),
                    "resource": machine_name,
                    "color": colors[m_id % len(colors)]
                })

        # Sort tasks by start time (optional for better visualization)
        gantt_data.sort(key=lambda x: (x["resource"], x["start"]))
        return gantt_data

    def _generate_flow_shop_gantt(self, sequence, processing_matrix):
        """Generate Gantt chart data for flow shop with distinct colors"""
        gantt_data = []
        num_machines = len(processing_matrix[0])
        num_jobs = len(sequence)

        colors = [
            '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
            '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf'
        ]

        # Calculate start times for each operation
        start_times = [[0] * num_machines for _ in range(num_jobs)]

        for i, job_idx in enumerate(sequence):
            color = colors[job_idx % len(colors)]
            for machine in range(num_machines):
                if i == 0 and machine == 0:
                    start_times[i][machine] = 0
                elif i == 0:
                    start_times[i][machine] = start_times[i][machine - 1] + processing_matrix[sequence[i]][machine - 1]
                elif machine == 0:
                    start_times[i][machine] = start_times[i - 1][machine] + processing_matrix[sequence[i - 1]][machine]
                else:
                    start_times[i][machine] = max(
                        start_times[i][machine - 1] + processing_matrix[sequence[i]][machine - 1],
                        start_times[i - 1][machine] + processing_matrix[sequence[i - 1]][machine]
                    )

                gantt_data.append({
                    'task': f'J{job_idx + 1} M{machine + 1}',
                    'start': start_times[i][machine],
                    'duration': processing_matrix[job_idx][machine],
                    'resource': f'Machine {machine + 1}',
                    'color': color
                })

        return gantt_data
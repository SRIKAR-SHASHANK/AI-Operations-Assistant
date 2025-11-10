import json
import time
import pandas as pd
from typing import Dict, Any, List
from openai import OpenAI
import os
from llm_parsers import LLMParser
from rl_agents import RLAgents
import numpy as np
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class CustomJSONEncoder(json.JSONEncoder):
    """Custom JSON encoder that handles NumPy types"""
    def default(self, obj):
        if isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.bool_):
            return bool(obj)
        return super().default(obj)

class RLManager:
    def __init__(self):
        self.llm_parser = LLMParser()
        self.rl_agents = RLAgents()
        self.client = None
        self.working_model = "deepseek/deepseek-chat-v3.1:free"
        self._setup_openrouter()

    def _setup_openrouter(self):
        """Setup OpenRouter API configuration - called only once"""
        api_key = os.getenv("OPENROUTER_API_KEY")

        if not api_key:
            print("❌ No OPENROUTER_API_KEY found in environment")
            return

        if not api_key.startswith('sk-or-v1-'):
            print(f"❌ Invalid API key format. Should start with 'sk-or-v1-', got: {api_key[:10]}...")
            return

        try:
            self.client = OpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=api_key,
            )
            print("✅ OpenRouter API configured successfully")

        except Exception as e:
            print(f"❌ Failed to initialize OpenRouter client: {e}")
            self.client = None

    def process_request(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Main method to process user requests"""
        start_time = time.time()

        try:
            # Step 1: Determine problem type and extract parameters
            if input_data['method'] == 'text':
                problem_data = self.llm_parser.parse_text_question(input_data['question'])
            elif input_data['method'] == 'csv':
                problem_data = self.llm_parser.parse_csv_data(input_data['dataframe'], input_data['type'])
            else:  # manual
                problem_data = input_data

            # Step 2: Validate and enhance problem data
            problem_data = self.validate_problem_data(problem_data)

            # Step 3: Run appropriate RL agent
            results = self.run_rl_agent(problem_data)

            # Step 4: Generate explanation
            explanation = self.generate_explanation(problem_data, results)
            results['explanation'] = explanation
            results['processing_time'] = time.time() - start_time

            return results

        except Exception as e:
            return {
                'error': str(e),
                'processing_time': time.time() - start_time
            }

    def validate_problem_data(self, problem_data: Dict[str, Any]) -> Dict[str, Any]:
        """Validate and enhance problem data"""
        required_fields = {
            'single-machine tardiness': ['processing_times', 'due_dates'],
            'parallel-machine makespan': ['processing_times', 'machines'],
            'flow-shop sequencing': ['processing_matrix', 'machines', 'jobs'],
            'inventory management': ['demand', 'holding_cost', 'ordering_cost']
        }

        problem_type = problem_data['type'].lower()

        for field in required_fields.get(problem_type, []):
            if field not in problem_data:
                # Provide default values for demo
                if field == 'processing_times':
                    problem_data[field] = [3, 5, 2, 7, 4]
                elif field == 'due_dates':
                    problem_data[field] = [8, 10, 15, 20, 12]
                elif field == 'machines':
                    problem_data[field] = 2
                elif field == 'jobs':
                    problem_data[field] = len(problem_data.get('processing_times', [5]))
                elif field == 'demand':
                    problem_data[field] = [10, 15, 20, 18, 25]
                elif field == 'holding_cost':
                    problem_data[field] = 1.0
                elif field == 'ordering_cost':
                    problem_data[field] = 50.0

        # Convert all numpy types to native Python types
        problem_data = self.convert_numpy_types(problem_data)

        return problem_data

    def convert_numpy_types(self, data):
        """Recursively convert numpy types to native Python types"""
        if isinstance(data, dict):
            return {key: self.convert_numpy_types(value) for key, value in data.items()}
        elif isinstance(data, list):
            return [self.convert_numpy_types(item) for item in data]
        elif isinstance(data, (np.integer, np.int64, np.int32)):
            return int(data)
        elif isinstance(data, (np.floating, np.float64, np.float32)):
            return float(data)
        elif isinstance(data, np.ndarray):
            return data.tolist()
        elif isinstance(data, np.bool_):
            return bool(data)
        else:
            return data

    def run_rl_agent(self, problem_data: Dict[str, Any]) -> Dict[str, Any]:
        """Run the appropriate RL agent based on problem type"""
        problem_type = problem_data['type'].lower()

        if 'single-machine' in problem_type or 'tardiness' in problem_type:
            return self.rl_agents.solve_single_machine_tardiness(problem_data)
        elif 'parallel-machine' in problem_type or 'makespan' in problem_type:
            return self.rl_agents.solve_parallel_machine_makespan(problem_data)
        elif 'flow-shop' in problem_type or 'sequencing' in problem_type:
            return self.rl_agents.solve_flow_shop_sequencing(problem_data)
        elif 'inventory' in problem_type:
            return self.rl_agents.solve_inventory_management(problem_data)
        elif 'resource allocation' in problem_type:
            return self.rl_agents.solve_resource_allocation(problem_data)
        else:
            # Default to single machine tardiness
            problem_data['type'] = 'single-machine tardiness'
            return self.rl_agents.solve_single_machine_tardiness(problem_data)

    def generate_explanation(self, problem_data: Dict[str, Any], results: Dict[str, Any]) -> str:
        """Generate AI explanation for the results"""

        # Convert numpy types before JSON serialization
        problem_data_clean = self.convert_numpy_types(problem_data)
        results_clean = self.convert_numpy_types(results)

        # Check if we have a valid API client
        if not self.client:
            return self._generate_basic_explanation(problem_data_clean, results_clean)

        # Use the working model directly - no testing
        try:
            prompt = f"""
            Explain the following operations research problem solution in clear, plain English for students:

            PROBLEM TYPE: {problem_data_clean.get('type', 'Unknown')}

            Key parameters: {problem_data_clean}
            Solution: {results_clean}

            Structure your explanation with:
            1. Problem definition
            2. RL approach used
            3. Optimal solution meaning
            4. Key insights
            5. Real-world applications

            Use plain text only.
            """

            response = self.client.chat.completions.create(
                extra_headers={
                    "HTTP-Referer": "https://localhost:8501",
                    "X-Title": "AI Operations Assistant",
                },
                model=self.working_model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=600,
                temperature=0.7
            )

            explanation = response.choices[0].message.content.strip()
            # Basic cleaning
            explanation = ''.join(char for char in explanation if char.isprintable() or char in '\n\t ')

            return explanation

        except Exception as e:
            print(f"❌ AI explanation failed: {e}")
            return self._generate_basic_explanation(problem_data_clean, results_clean)

    def _generate_basic_explanation(self, problem_data: Dict[str, Any], results: Dict[str, Any]) -> str:
        """Generate a basic explanation when OpenRouter is unavailable"""
        return f"""
## 🧠 Problem Analysis & Solution Explanation

### Problem Type: {problem_data.get('type', 'Unknown').title()}

**Problem Overview:**
This is a {problem_data.get('type', 'scheduling')} problem where we aim to optimize operations using Reinforcement Learning.

**Solution Approach:**
The system used Q-learning to explore different scheduling policies and learn the optimal strategy through {self.rl_agents.episodes} training episodes.

**Key Results:**
- **Objective Value:** {results.get('objective_value', 'N/A')}
- **Optimal Sequence/Schedule:** {results.get('solution', {})}

**Learning Process:**
The RL agent started with random exploration and gradually learned which actions lead to better outcomes. The learning curve shows the improvement in solution quality over time.

**Practical Implications:**
This solution demonstrates how RL can be applied to complex operations problems to find near-optimal solutions efficiently.
"""
import json
import re
import pandas as pd
from typing import Dict, Any, List
from openai import OpenAI
import os
import numpy as np
from dotenv import load_dotenv

load_dotenv()

class LLMParser:
    def __init__(self):
        self.problem_templates = self._load_problem_templates()
        self.client = None
        self.working_model = "deepseek/deepseek-chat-v3.1:free"
        self._setup_client()

    def _setup_client(self):
        """Setup OpenAI client for OpenRouter - called only once"""
        api_key = os.getenv("OPENROUTER_API_KEY")
        if api_key and api_key.startswith('sk-or-v1-'):
            try:
                self.client = OpenAI(
                    base_url="https://openrouter.ai/api/v1",
                    api_key=api_key,
                )
                print("✅ LLM Parser configured successfully")

            except Exception as e:
                print(f"Error setting up OpenRouter client: {e}")
                self.client = None

    def _load_problem_templates(self) -> Dict[str, Any]:
        """Define templates for different problem types"""
        return {
            "single-machine tardiness": {
                "parameters": ["processing_times", "due_dates", "weights", "release_times"],
                "description": "Minimize total tardiness on a single machine"
            },
            "parallel-machine makespan": {
                "parameters": ["processing_times", "machines", "machine_speeds", "setup_times"],
                "description": "Minimize makespan on parallel machines"
            },
            "flow-shop sequencing": {
                "parameters": ["processing_matrix", "jobs", "machines"],
                "description": "Find optimal sequence for flow shop scheduling"
            },
            "inventory management": {
                "parameters": ["demand", "holding_cost", "ordering_cost", "shortage_cost", "initial_inventory"],
                "description": "Optimize inventory policy to minimize costs"
            }
        }

    def parse_text_question(self, question: str) -> Dict[str, Any]:
        """Parse natural language question to extract problem parameters"""

        # Try OpenRouter if available
        if self.client:
            try:
                SYSTEM_PROMPT = """
                Convert user scheduling and operations problems into JSON format.
                Extract problem type and parameters from the user's question.

                Problem types can be:
                - "single-machine tardiness": minimize total tardiness on single machine
                - "parallel-machine makespan": minimize makespan on parallel machines  
                - "flow-shop sequencing": find optimal sequence for flow shop
                - "inventory management": optimize inventory policy
                - "resource allocation": allocate resources optimally

                Return ONLY valid JSON with this structure:
                {
                    "type": "problem_type",
                    "parameters": {
                        "processing_times": [array of numbers],
                        "due_dates": [array of numbers],
                        "machines": number,
                        "demand": [array of numbers],
                        "holding_cost": number,
                        "ordering_cost": number
                        // include other relevant parameters
                    }
                }
                """

                response = self.client.chat.completions.create(
                    extra_headers={
                        "HTTP-Referer": "https://localhost:8501",
                        "X-Title": "AI Operations Assistant",
                    },
                    model=self.working_model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": question}
                    ],
                    max_tokens=1000
                )

                result_text = response.choices[0].message.content.strip()
                # Clean the response to extract only JSON
                json_match = re.search(r'\{.*\}', result_text, re.DOTALL)
                if json_match:
                    parsed_data = json.loads(json_match.group())
                    parsed_data = self._format_parsed_data(parsed_data)
                    print("✅ Successfully parsed question with LLM")
                    return parsed_data

            except Exception as e:
                print(f"LLM parsing failed, using fallback: {e}")

        # Fallback to regex parsing
        print("🔄 Using fallback parsing (regex)")
        return self._fallback_parsing(question)

    def _format_parsed_data(self, parsed_data: Dict[str, Any]) -> Dict[str, Any]:
        """Format parsed data into standardized structure"""
        problem_type = parsed_data.get('type', '').lower()
        parameters = parsed_data.get('parameters', {})

        # Merge parameters into main dictionary
        result = {'type': problem_type}
        result.update(parameters)

        return result

    def _fallback_parsing(self, question: str) -> Dict[str, Any]:
        """Fallback parsing using regex patterns"""

        question_lower = question.lower()

        # Pattern for single machine tardiness
        tardiness_pattern = r'processing times?.*?\[([\d\s,]+)\].*?due dates?.*?\[([\d\s,]+)\]'
        match = re.search(tardiness_pattern, question, re.IGNORECASE)

        if match or 'tardiness' in question_lower:
            if match:
                processing_times = [float(x.strip()) for x in match.group(1).split(',')]
                due_dates = [float(x.strip()) for x in match.group(2).split(',')]
            else:
                processing_times = [3, 5, 2, 7, 4]
                due_dates = [8, 10, 15, 20, 12]

            return {
                'type': 'single-machine tardiness',
                'processing_times': processing_times,
                'due_dates': due_dates,
                'weights': [1] * len(processing_times)
            }

        # Pattern for parallel machines
        parallel_pattern = r'machines?.*?(\d+).*?processing times?.*?\[([\d\s,]+)\]'
        match = re.search(parallel_pattern, question, re.IGNORECASE)

        if match or 'parallel' in question_lower or 'makespan' in question_lower:
            if match:
                machines = int(match.group(1))
                processing_times = [float(x.strip()) for x in match.group(2).split(',')]
            else:
                machines = 2
                processing_times = [3, 5, 2, 7, 4]

            return {
                'type': 'parallel-machine makespan',
                'machines': machines,
                'processing_times': processing_times
            }

        # Pattern for inventory management
        if 'inventory' in question_lower or 'demand' in question_lower:
            demand_pattern = r'demand.*?\[([\d\s,]+)\]'
            match = re.search(demand_pattern, question, re.IGNORECASE)

            if match:
                demand = [float(x.strip()) for x in match.group(1).split(',')]
            else:
                demand = [10, 15, 20, 18, 25, 30, 22, 28, 35, 40]

            return {
                'type': 'inventory management',
                'demand': demand,
                'holding_cost': 1.0,
                'ordering_cost': 50.0,
                'shortage_cost': 5.0,
                'initial_inventory': 20
            }

        # Pattern for flow shop
        if 'flow shop' in question_lower or 'sequencing' in question_lower:
            return {
                'type': 'flow-shop sequencing',
                'jobs': 3,
                'machines': 3,
                'processing_matrix': [
                    [2, 3, 2],
                    [4, 1, 3],
                    [3, 2, 1]
                ]
            }

        # Default fallback
        return {
            'type': 'single-machine tardiness',
            'processing_times': [3, 5, 2, 7, 4],
            'due_dates': [8, 10, 15, 20, 12],
            'weights': [1, 1, 1, 1, 1]
        }

    def parse_csv_data(self, dataframe: pd.DataFrame, problem_type: str) -> Dict[str, Any]:
        """Parse CSV data based on problem type"""

        # Convert DataFrame to native Python types
        dataframe = dataframe.applymap(lambda x: x.item() if isinstance(x, (np.integer, np.floating)) else x)

        if problem_type == "single-machine tardiness":
            return self._parse_single_machine_csv(dataframe)
        elif problem_type == "parallel-machine makespan":
            return self._parse_parallel_machine_csv(dataframe)
        elif problem_type == "flow-shop sequencing":
            return self._parse_flow_shop_csv(dataframe)
        elif problem_type == "inventory management":
            return self._parse_inventory_csv(dataframe)
        else:
            return self._parse_general_csv(dataframe, problem_type)

    def _parse_single_machine_csv(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Parse CSV for single machine tardiness"""
        result = {'type': 'single-machine tardiness'}

        if 'processing_time' in df.columns:
            result['processing_times'] = df['processing_time'].tolist()
        if 'due_date' in df.columns:
            result['due_dates'] = df['due_date'].tolist()
        if 'weight' in df.columns:
            result['weights'] = df['weight'].tolist()
        else:
            result['weights'] = [1] * len(result.get('processing_times', []))

        return result

    def _parse_parallel_machine_csv(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Parse CSV for parallel machine makespan"""
        result = {'type': 'parallel-machine makespan'}

        if 'processing_time' in df.columns:
            result['processing_times'] = df['processing_time'].tolist()
        if 'machine' in df.columns:
            result['machines'] = int(df['machine'].iloc[0])
        else:
            result['machines'] = 2  # default

        return result

    def _parse_flow_shop_csv(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Parse CSV for flow shop sequencing"""
        result = {'type': 'flow-shop sequencing'}

        # Assume columns are machines, rows are jobs
        processing_cols = [col for col in df.columns if 'machine' in col.lower() or col.isdigit()]

        if processing_cols:
            result['processing_matrix'] = df[processing_cols].values.tolist()
            result['jobs'] = len(df)
            result['machines'] = len(processing_cols)
        else:
            # Use all numeric columns
            numeric_cols = df.select_dtypes(include=['number']).columns
            result['processing_matrix'] = df[numeric_cols].values.tolist()
            result['jobs'] = len(df)
            result['machines'] = len(numeric_cols)

        return result

    def _parse_inventory_csv(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Parse CSV for inventory management"""
        result = {'type': 'inventory management'}

        if 'demand' in df.columns:
            result['demand'] = df['demand'].tolist()
        if 'period' in df.columns:
            result['periods'] = len(df)

        return result

    def _parse_general_csv(self, df: pd.DataFrame, problem_type: str) -> Dict[str, Any]:
        """General CSV parsing"""
        return {
            'type': problem_type,
            'data': df.to_dict('list'),
            'note': 'Used raw CSV data with manual parameter mapping'
        }
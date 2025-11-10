import streamlit as st
import pandas as pd
import json
import time
import plotly.graph_objects as go
import plotly.express as px
from rl_manager import RLManager
import os
import numpy as np


class OperationsAssistantApp:
    def __init__(self):
        self.rl_manager = RLManager()
        self.setup_page()

    def setup_page(self):
        st.set_page_config(
            page_title="AI Operations Assistant",
            page_icon="🤖",
            layout="wide"
        )

        st.title("🤖 AI Operations Assistant")
        st.markdown("Intelligent Scheduling and Planning using Reinforcement Learning")

    def sidebar_inputs(self):
        st.sidebar.header("📊 Input Methods")

        input_method = st.sidebar.radio(
            "Choose input method:",
            ["Text Question", "CSV Upload", "Manual Input"]
        )

        if input_method == "Text Question":
            return self.text_input_section()
        elif input_method == "CSV Upload":
            return self.csv_input_section()
        else:
            return self.manual_input_section()

    def text_input_section(self):
        st.header("📝 Problem Description")

        problem_types = [
            "Single-machine tardiness",
            "Parallel-machine makespan",
            "Flow-shop sequencing",
            "Machine allocation under budget",
            "Resource-constrained project scheduling",
            "Inventory Management",
            "Resource Allocation"
        ]

        selected_type = st.selectbox("Select problem type:", problem_types)

        question = st.text_area(
            "Describe your operations problem:",
            height=150,
            placeholder="""Example: 
I have 5 jobs with processing times [3, 5, 2, 7, 4] and due dates [8, 10, 15, 20, 12]. 
Minimize total tardiness on a single machine."""
        )

        if st.button("🚀 Analyze with RL", type="primary"):
            return {"method": "text", "question": question, "type": selected_type}
        return None

    def csv_input_section(self):
        st.header("📁 Upload CSV File")

        uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                st.subheader("Preview of uploaded data:")
                st.dataframe(df.head())

                problem_type = st.selectbox(
                    "Select problem type for analysis:",
                    [
                        "Single-machine tardiness",
                        "Parallel-machine makespan",
                        "Flow-shop sequencing",
                        "Machine allocation under budget",
                        "Resource-constrained project scheduling",
                        "Inventory Management",
                        "Resource Allocation"
                    ]
                )

                if st.button("🚀 Process with RL", type="primary"):
                    return {
                        "method": "csv",
                        "file": uploaded_file,
                        "dataframe": df,
                        "type": problem_type
                    }

            except Exception as e:
                st.error(f"Error reading CSV file: {e}")

        return None

    def manual_input_section(self):
        st.header("🛠️ Manual Data Input")

        problem_type = st.selectbox(
            "Problem Type:",
            [
                "Single-machine tardiness",
                "Parallel-machine makespan",
                "Flow-shop sequencing",
                "Machine allocation under budget",
                "Resource-constrained project scheduling",
                "Inventory Management",
                "Resource Allocation"
            ]
        )

        # Dynamic input fields based on problem type
        if problem_type == "Single-machine tardiness":
            return self.single_machine_inputs(problem_type)
        elif problem_type == "Parallel-machine makespan":
            return self.parallel_machine_inputs(problem_type)
        elif problem_type == "Flow-shop sequencing":
            return self.flow_shop_inputs(problem_type)
        elif problem_type == "Inventory Management":
            return self.inventory_inputs(problem_type)
        else:
            return self.general_inputs(problem_type)

    def single_machine_inputs(self, problem_type):
        st.subheader("Single Machine Tardiness Parameters")

        col1, col2 = st.columns(2)

        with col1:
            jobs = st.number_input("Number of jobs:", min_value=1, max_value=50, value=5)
            processing_times = st.text_input("Processing times (comma separated):", "3,5,2,7,4")
            due_dates = st.text_input("Due dates (comma separated):", "8,10,15,20,12")

        with col2:
            weights = st.text_input("Weights (comma separated, optional):", "1,1,1,1,1")
            release_times = st.text_input("Release times (comma separated, optional):", "0,0,0,0,0")

        if st.button("🚀 Solve with RL", type="primary"):
            try:
                data = {
                    "method": "manual",
                    "type": problem_type,
                    "jobs": int(jobs),
                    "processing_times": [float(x.strip()) for x in processing_times.split(",")],
                    "due_dates": [float(x.strip()) for x in due_dates.split(",")],
                    "weights": [float(x.strip()) for x in weights.split(",")] if weights else [1] * int(jobs),
                    "release_times": [float(x.strip()) for x in
                                      release_times.split(",")] if release_times else [0] * int(jobs)
                }
                return data
            except Exception as e:
                st.error(f"Error parsing input: {e}")

        return None

    def parallel_machine_inputs(self, problem_type):
        st.subheader("Parallel Machine Makespan Parameters")

        col1, col2 = st.columns(2)

        with col1:
            jobs = st.number_input("Number of jobs:", min_value=1, max_value=50, value=5)
            machines = st.number_input("Number of machines:", min_value=1, max_value=10, value=2)
            processing_times = st.text_input("Processing times (comma separated):", "3,5,2,7,4")

        with col2:
            machine_speeds = st.text_input("Machine speeds (comma separated, optional):", "1,1")
            setup_times = st.text_input("Setup times (comma separated, optional):", "0,0,0,0,0")

        if st.button("🚀 Solve with RL", type="primary"):
            try:
                data = {
                    "method": "manual",
                    "type": problem_type,
                    "jobs": int(jobs),
                    "machines": int(machines),
                    "processing_times": [float(x.strip()) for x in processing_times.split(",")],
                    "machine_speeds": [float(x.strip()) for x in
                                       machine_speeds.split(",")] if machine_speeds else [1] * int(machines),
                    "setup_times": [float(x.strip()) for x in setup_times.split(",")] if setup_times else [0] * int(
                        jobs)
                }
                return data
            except Exception as e:
                st.error(f"Error parsing input: {e}")

        return None

    def flow_shop_inputs(self, problem_type):
        st.subheader("Flow Shop Sequencing Parameters")

        jobs = st.number_input("Number of jobs:", min_value=1, max_value=20, value=3)
        machines = st.number_input("Number of machines:", min_value=1, max_value=10, value=3)

        st.write("Processing times matrix (rows: jobs, columns: machines):")
        processing_matrix = []

        for i in range(jobs):
            cols = st.columns(machines)
            job_times = []
            for j in range(machines):
                with cols[j]:
                    time_val = st.number_input(f"Job {i + 1} Machine {j + 1}:",
                                               min_value=0.0, value=float((i + 1) * (j + 1)),
                                               key=f"fs_{i}_{j}")
                    job_times.append(time_val)
            processing_matrix.append(job_times)

        if st.button("🚀 Solve with RL", type="primary"):
            data = {
                "method": "manual",
                "type": problem_type,
                "jobs": int(jobs),
                "machines": int(machines),
                "processing_matrix": processing_matrix
            }
            return data

        return None

    def inventory_inputs(self, problem_type):
        st.subheader("Inventory Management Parameters")

        col1, col2 = st.columns(2)

        with col1:
            periods = st.number_input("Number of periods:", min_value=1, max_value=52, value=10)
            demand = st.text_input("Demand per period (comma separated):", "10,15,20,18,25,30,22,28,35,40")
            holding_cost = st.number_input("Holding cost per unit:", min_value=0.0, value=1.0)

        with col2:
            ordering_cost = st.number_input("Ordering cost:", min_value=0.0, value=50.0)
            shortage_cost = st.number_input("Shortage cost per unit:", min_value=0.0, value=5.0)
            initial_inventory = st.number_input("Initial inventory:", min_value=0, value=20)

        if st.button("🚀 Solve with RL", type="primary"):
            try:
                data = {
                    "method": "manual",
                    "type": problem_type,
                    "periods": int(periods),
                    "demand": [float(x.strip()) for x in demand.split(",")],
                    "holding_cost": float(holding_cost),
                    "ordering_cost": float(ordering_cost),
                    "shortage_cost": float(shortage_cost),
                    "initial_inventory": int(initial_inventory)
                }
                return data
            except Exception as e:
                st.error(f"Error parsing input: {e}")

        return None

    def general_inputs(self, problem_type):
        st.subheader(f"{problem_type} Parameters")

        st.info(f"Manual input for {problem_type} will be processed through LLM analysis.")
        description = st.text_area("Describe your specific problem scenario:")

        if st.button("🚀 Analyze with RL", type="primary"):
            return {
                "method": "text",
                "question": f"{problem_type}: {description}",
                "type": problem_type
            }

        return None

    def display_results(self, results):
        st.header("📈 Results")

        if 'error' in results:
            st.error(f"Error processing request: {results['error']}")
            return

        if not results:
            st.error("No results to display")
            return

        # Summary metrics
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Optimal Objective Value", f"{results.get('objective_value', 'N/A'):.2f}")
        with col2:
            st.metric("Solution Found", "Yes" if results.get('solution') else "No")
        with col3:
            st.metric("Processing Time", f"{results.get('processing_time', 0):.2f}s")

        # Solution details
        st.subheader("Optimal Solution")
        if results.get('solution'):
            # Convert numpy types before displaying
            solution_clean = self.convert_numpy_types(results['solution'])
            st.json(solution_clean)

        # Gantt Chart if applicable
        if results.get('gantt_data'):
            self.plot_gantt_chart(results['gantt_data'])

        # Learning curve if available
        if results.get('learning_curve'):
            self.plot_learning_curve(results['learning_curve'])

        # Explanation
        if results.get('explanation'):
            st.subheader("🧠 AI Explanation")
            st.markdown(results['explanation'])

    def convert_numpy_types(self, data):
        """Convert numpy types to native Python types for display"""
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

    def plot_gantt_chart(self, gantt_data):
        fig = go.Figure()

        # Group by resource for better organization
        resources = sorted(set(task['resource'] for task in gantt_data))

        for task in gantt_data:
            fig.add_trace(go.Bar(
                name=task['task'],
                x=[task['duration']],
                y=[task['resource']],
                orientation='h',
                base=task['start'],
                marker_color=task.get('color', '#1f77b4'),
                text=task['task'],
                textposition='inside',
                insidetextanchor='middle',
                hovertemplate=(
                    f"<b>{task['task']}</b><br>"
                    f"Machine: {task['resource']}<br>"
                    f"Start: {task['start']}<br>"
                    f"Duration: {task['duration']}<br>"
                    f"End: {task['start'] + task['duration']}<br>"
                    "<extra></extra>"
                )
            ))

        fig.update_layout(
            title="Schedule Gantt Chart",
            xaxis_title="Time",
            yaxis_title="Machines/Resources",
            showlegend=True,
            barmode='stack',
            height=400,
            yaxis={'categoryorder': 'array', 'categoryarray': resources}
        )

        st.plotly_chart(fig, width='stretch')

    def plot_learning_curve(self, learning_data):
        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=list(range(len(learning_data))),
            y=learning_data,
            mode='lines',
            name='Learning Progress'
        ))

        fig.update_layout(
            title="RL Agent Learning Curve",
            xaxis_title="Episode",
            yaxis_title="Objective Value",
            showlegend=True
        )

        st.plotly_chart(fig, width=True)

    def run(self):
        input_data = self.sidebar_inputs()

        if input_data:
            with st.spinner("🤖 Analyzing problem with AI and RL..."):
                try:
                    results = self.rl_manager.process_request(input_data)
                    self.display_results(results)
                except Exception as e:
                    st.error(f"Error processing request: {str(e)}")
                    st.exception(e)


if __name__ == "__main__":
    app = OperationsAssistantApp()
    app.run()
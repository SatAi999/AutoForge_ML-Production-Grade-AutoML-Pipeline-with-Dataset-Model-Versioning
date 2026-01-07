"""
AutoForge ML - Streamlit Dashboard
===================================
Interactive dashboard for ML pipeline visualization and model training.

Features:
- Dataset upload and versioning
- One-click model training
- Real-time experiment tracking
- Model leaderboard
- Confusion matrix visualization
- Best model details and versioning

Launch: streamlit run app.py

Author: MLOps Engineer
"""

import os
import sys
import yaml
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import DataLoader
from src.model_factory import ModelFactory, ModelConfig
from src.trainer import MLflowTrainer
from src.registry import ModelRegistry
import mlflow


# Page Configuration
st.set_page_config(
    page_title="AutoForge ML - AutoML Pipeline",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #555;
        margin-top: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .success-box {
        background-color: #d4edda;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #28a745;
    }
    .info-box {
        background-color: #d1ecf1;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #17a2b8;
    }
    </style>
""", unsafe_allow_html=True)


def load_config():
    """Load configuration from YAML file."""
    try:
        with open('config.yaml', 'r') as f:
            return yaml.safe_load(f)
    except:
        # Default config
        return {
            'mlflow': {
                'experiment_name': 'AutoForge_ML_Experiments',
                'tracking_uri': 'mlruns',
                'model_registry_name': 'AutoForge_Best_Model'
            },
            'data': {
                'test_size': 0.2,
                'random_seed': 42
            },
            'metadata': {
                'project_name': 'AutoForge ML',
                'version': '1.0.0',
                'author': 'MLOps Engineer'
            }
        }


def main():
    """Main application function."""
    
    # Load configuration
    config = load_config()
    
    # Header
    st.markdown('<h1 class="main-header">🚀 AutoForge ML</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #666;">Production-Grade AutoML Pipeline with Dataset & Model Versioning</p>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.image("https://img.icons8.com/color/96/000000/artificial-intelligence.png", width=100)
        st.title("⚙️ Configuration")
        
        st.markdown("### 📊 Data Settings")
        test_size = st.slider("Test Size", 0.1, 0.4, config['data']['test_size'], 0.05)
        random_seed = st.number_input("Random Seed", value=config['data']['random_seed'], step=1)
        
        st.markdown("### 🔬 MLflow Settings")
        st.text_input("Experiment Name", value=config['mlflow']['experiment_name'], disabled=True)
        st.text_input("Tracking URI", value=config['mlflow']['tracking_uri'], disabled=True)
        
        st.markdown("---")
        st.markdown("### 📚 Quick Links")
        st.markdown("- [MLflow UI](http://localhost:5000)")
        st.markdown("- [DVC Documentation](https://dvc.org)")
        st.markdown("- [Project GitHub](#)")
        
        st.markdown("---")
        st.markdown(f"**Version:** {config['metadata']['version']}")
        st.markdown(f"**Author:** {config['metadata']['author']}")
    
    # Main Content Tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📁 Dataset & Training",
        "📊 Leaderboard",
        "🎯 Model Details",
        "📈 Experiment Tracking"
    ])
    
    # Tab 1: Dataset Upload & Training
    with tab1:
        st.markdown('<h2 class="sub-header">📁 Dataset Management</h2>', unsafe_allow_html=True)
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # File upload
            uploaded_file = st.file_uploader(
                "Upload CSV Dataset",
                type=['csv'],
                help="Upload your dataset for automated model training"
            )
            
            # Use existing dataset option
            use_existing = st.checkbox("Use existing dataset from data/ folder")
            
            if use_existing:
                data_folder = Path('data')
                if data_folder.exists():
                    csv_files = list(data_folder.glob('*.csv'))
                    if csv_files:
                        selected_file = st.selectbox(
                            "Select dataset",
                            [f.name for f in csv_files]
                        )
                        dataset_path = data_folder / selected_file
                    else:
                        st.warning("No CSV files found in data/ folder")
                        dataset_path = None
                else:
                    st.warning("data/ folder not found")
                    dataset_path = None
            elif uploaded_file:
                # Save uploaded file
                dataset_path = Path('data') / uploaded_file.name
                dataset_path.parent.mkdir(exist_ok=True)
                with open(dataset_path, 'wb') as f:
                    f.write(uploaded_file.getbuffer())
                st.success(f"✅ Uploaded: {uploaded_file.name}")
            else:
                dataset_path = None
        
        with col2:
            if dataset_path and dataset_path.exists():
                # Preview dataset
                df_preview = pd.read_csv(dataset_path, nrows=5)
                st.markdown("**Dataset Preview:**")
                st.dataframe(df_preview, height=200)
                
                st.markdown(f"**Rows:** {len(pd.read_csv(dataset_path))}")
                st.markdown(f"**Columns:** {len(df_preview.columns)}")
        
        # Target column selection
        if dataset_path and dataset_path.exists():
            df = pd.read_csv(dataset_path)
            
            col1, col2 = st.columns(2)
            
            with col1:
                auto_detect = st.checkbox("Auto-detect target column", value=True)
                
                if not auto_detect:
                    target_column = st.selectbox(
                        "Select target column",
                        df.columns.tolist()
                    )
                else:
                    target_column = None
            
            with col2:
                register_best = st.checkbox(
                    "Register best model to Model Registry",
                    value=True,
                    help="Automatically register the best performing model"
                )
        
        st.markdown("---")
        
        # Training button
        if dataset_path and dataset_path.exists():
            col1, col2, col3 = st.columns([1, 2, 1])
            
            with col2:
                if st.button("🚀 Start Automated Training", type="primary", use_container_width=True):
                    run_training_pipeline(
                        dataset_path=str(dataset_path),
                        target_column=target_column,
                        test_size=test_size,
                        random_seed=random_seed,
                        config=config,
                        register_best=register_best
                    )
        else:
            st.info("👆 Please upload or select a dataset to begin training")
    
    # Tab 2: Model Leaderboard
    with tab2:
        st.markdown('<h2 class="sub-header">🏆 Model Leaderboard</h2>', unsafe_allow_html=True)
        
        display_leaderboard(config)
    
    # Tab 3: Model Details
    with tab3:
        st.markdown('<h2 class="sub-header">🎯 Best Model Details</h2>', unsafe_allow_html=True)
        
        display_best_model(config)
    
    # Tab 4: Experiment Tracking
    with tab4:
        st.markdown('<h2 class="sub-header">📈 MLflow Experiment Tracking</h2>', unsafe_allow_html=True)
        
        display_experiments(config)


def run_training_pipeline(
    dataset_path: str,
    target_column: str,
    test_size: float,
    random_seed: int,
    config: dict,
    register_best: bool
):
    """Execute the complete training pipeline."""
    
    with st.spinner('🔄 Running automated ML pipeline...'):
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            # Step 1: Load Data
            status_text.text("📊 Loading and preprocessing data...")
            progress_bar.progress(10)
            
            data_loader = DataLoader(random_seed=random_seed)
            X_train, X_test, y_train, y_test, feature_names = data_loader.load_data(
                filepath=dataset_path,
                target_column=target_column,
                test_size=test_size
            )
            
            preprocessor = data_loader.create_preprocessor(X_train)
            dataset_metadata = data_loader.get_metadata()
            dataset_hash = dataset_metadata['dataset_hash']
            
            progress_bar.progress(20)
            
            # Step 2: Initialize Trainer
            status_text.text("🔬 Initializing MLflow experiment...")
            
            trainer = MLflowTrainer(
                experiment_name=config['mlflow']['experiment_name'],
                tracking_uri=config['mlflow']['tracking_uri']
            )
            
            progress_bar.progress(30)
            
            # Step 3: Train Models
            status_text.text("🤖 Training multiple models (this may take a few minutes)...")
            
            model_config = ModelConfig(config.get('training', {}))
            
            results = trainer.train_all_models(
                X_train=X_train,
                X_test=X_test,
                y_train=y_train,
                y_test=y_test,
                preprocessor=preprocessor,
                dataset_hash=dataset_hash,
                feature_names=feature_names,
                model_config=model_config
            )
            
            progress_bar.progress(80)
            
            # Step 4: Register Best Model
            if register_best:
                status_text.text("📦 Registering best model...")
                
                best_model_info = trainer.get_best_model_info()
                
                if best_model_info:
                    registry = ModelRegistry(
                        tracking_uri=config['mlflow']['tracking_uri'],
                        registry_name=config['mlflow']['model_registry_name']
                    )
                    
                    best_result = next(
                        r for r in results if r['model_name'] == best_model_info['model_name']
                    )
                    
                    registry.promote_best_model(
                        run_id=best_model_info['run_id'],
                        model_name=best_model_info['model_name'],
                        dataset_hash=dataset_hash,
                        algorithm=best_model_info['model_name'],
                        metrics=best_result['metrics'],
                        author=config['metadata']['author']
                    )
            
            progress_bar.progress(100)
            status_text.text("✅ Training completed successfully!")
            
            # Display results
            st.success("🎉 Training Pipeline Completed!")
            
            # Show leaderboard
            leaderboard = trainer.get_leaderboard()
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Models Trained", len(results))
            with col2:
                st.metric("Best Model", trainer.best_model_name)
            with col3:
                st.metric("Best F1-Score", f"{trainer.best_score:.4f}")
            with col4:
                st.metric("Dataset Hash", dataset_hash[:12] + "...")
            
            st.markdown("### 📊 Performance Comparison")
            st.dataframe(leaderboard, use_container_width=True)
            
            # Visualization
            plot_metrics_comparison(leaderboard)
            
        except Exception as e:
            st.error(f"❌ Error during training: {str(e)}")
            st.exception(e)


def display_leaderboard(config: dict):
    """Display model leaderboard from MLflow."""
    
    try:
        mlflow.set_tracking_uri(config['mlflow']['tracking_uri'])
        experiment = mlflow.get_experiment_by_name(config['mlflow']['experiment_name'])
        
        if experiment is None:
            st.info("No experiments found. Train models first!")
            return
        
        # Get all runs
        runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
        
        if runs.empty:
            st.info("No training runs found. Start training to see results!")
            return
        
        # Extract relevant columns
        leaderboard_data = []
        
        for _, run in runs.iterrows():
            leaderboard_data.append({
                'Model': run.get('params.model_type', 'Unknown'),
                'Accuracy': run.get('metrics.test_accuracy', 0),
                'Precision': run.get('metrics.test_precision_weighted', 0),
                'Recall': run.get('metrics.test_recall_weighted', 0),
                'F1-Score': run.get('metrics.test_f1_weighted', 0),
                'Run ID': run['run_id'][:8],
                'Start Time': run['start_time']
            })
        
        leaderboard = pd.DataFrame(leaderboard_data)
        leaderboard = leaderboard.sort_values('F1-Score', ascending=False)
        
        # Display
        st.dataframe(
            leaderboard.style.highlight_max(subset=['Accuracy', 'Precision', 'Recall', 'F1-Score'], color='lightgreen'),
            use_container_width=True
        )
        
        # Visualization
        plot_metrics_comparison(leaderboard)
        
    except Exception as e:
        st.error(f"Error loading leaderboard: {str(e)}")


def display_best_model(config: dict):
    """Display details of the best model."""
    
    try:
        registry = ModelRegistry(
            tracking_uri=config['mlflow']['tracking_uri'],
            registry_name=config['mlflow']['model_registry_name']
        )
        
        # Get production model versions
        versions = registry.list_model_versions()
        
        if not versions:
            st.info("No registered models found. Train and register a model first!")
            return
        
        # Get latest version
        latest_version = versions[0]
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📦 Model Information")
            st.markdown(f"**Version:** {latest_version.version}")
            st.markdown(f"**Stage:** {latest_version.current_stage}")
            st.markdown(f"**Run ID:** {latest_version.run_id}")
            
            # Get tags
            metadata = registry.get_model_metadata(
                config['mlflow']['model_registry_name'],
                latest_version.version
            )
            
            if metadata.get('tags'):
                st.markdown("### 🏷️ Metadata Tags")
                for key, value in metadata['tags'].items():
                    st.markdown(f"- **{key}:** {value}")
        
        with col2:
            st.markdown("### 📊 Performance Metrics")
            
            tags = metadata.get('tags', {})
            
            metrics = {
                'Accuracy': float(tags.get('test_accuracy', 0)),
                'Precision': float(tags.get('test_precision', 0)),
                'Recall': float(tags.get('test_recall', 0)),
                'F1-Score': float(tags.get('test_f1_score', 0))
            }
            
            for metric, value in metrics.items():
                st.metric(metric, f"{value:.4f}")
        
    except Exception as e:
        st.error(f"Error loading model details: {str(e)}")


def display_experiments(config: dict):
    """Display MLflow experiments."""
    
    try:
        mlflow.set_tracking_uri(config['mlflow']['tracking_uri'])
        experiment = mlflow.get_experiment_by_name(config['mlflow']['experiment_name'])
        
        if experiment is None:
            st.info("No experiments found.")
            return
        
        st.markdown(f"**Experiment ID:** {experiment.experiment_id}")
        st.markdown(f"**Artifact Location:** {experiment.artifact_location}")
        
        # Get all runs
        runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
        
        st.markdown(f"### Total Runs: {len(runs)}")
        
        # Display runs
        if not runs.empty:
            st.dataframe(
                runs[['run_id', 'start_time', 'params.model_type', 'metrics.test_f1_weighted']].head(20),
                use_container_width=True
            )
        
        # MLflow UI link
        st.markdown("---")
        st.markdown("### 🔗 Access Full MLflow UI")
        st.markdown("Run: `mlflow ui` in terminal and visit http://localhost:5000")
        
    except Exception as e:
        st.error(f"Error loading experiments: {str(e)}")


def plot_metrics_comparison(leaderboard: pd.DataFrame):
    """Create interactive Plotly chart for metrics comparison."""
    
    if leaderboard.empty:
        return
    
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    available_metrics = [m for m in metrics if m in leaderboard.columns]
    
    if not available_metrics:
        return
    
    # Create subplot
    fig = go.Figure()
    
    for metric in available_metrics:
        fig.add_trace(go.Bar(
            name=metric,
            x=leaderboard['Model'],
            y=leaderboard[metric],
            text=leaderboard[metric].round(3),
            textposition='auto',
        ))
    
    fig.update_layout(
        title='Model Performance Comparison',
        xaxis_title='Model',
        yaxis_title='Score',
        barmode='group',
        height=400,
        template='plotly_white'
    )
    
    st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    main()

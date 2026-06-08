import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import numpy as np
from typing import Optional

DATA_PATH = Path(__file__).parent / "data" / "dashboard_input.csv"
MODEL_PATH = Path(__file__).parent / "models" / "random_forest.pkl"

@st.cache_data
def load_dashboard_data(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def build_summary(df: pd.DataFrame) -> dict:
    total_assets = len(df)
    failing_assets = int(df['Failure_Label'].sum()) if 'Failure_Label' in df else 0
    avg_workload = float(df['Workload_Pct'].mean()) if 'Workload_Pct' in df else None
    avg_temp = float(df['Average_Operating_Temperature'].mean()) if 'Average_Operating_Temperature' in df else None
    return {
        'Total Assets': total_assets,
        'Failure Events': failing_assets,
        'Avg Workload (%)': round(avg_workload, 2) if avg_workload is not None else 'N/A',
        'Avg Temp (C)': round(avg_temp, 2) if avg_temp is not None else 'N/A',
    }


def main():
    st.set_page_config(page_title='SmartStore-AI: Intelligent IT Asset Lifecycle & Failure Predictor', layout='wide')

    st.markdown(
        """
    ## :computer: SmartStore-AI: Intelligent IT Asset Lifecycle & Failure Predictor
    _Live monitoring console and model benchmarking for workload forecasting._
    """
    )

    if not DATA_PATH.exists():
        st.error(f'Missing dashboard data file: {DATA_PATH}')
        st.info('Run `python main.py` first to generate `data/dashboard_input.csv`.')
        return

    df = load_dashboard_data(DATA_PATH)

    tab_live, tab_bench = st.tabs(["Live Monitoring Console", "Model Benchmarking & Architecture Choice"])

    with tab_live:
        st.header('Live Monitoring Console')
        summary = build_summary(df)
        col1, col2, col3, col4 = st.columns(4)
        col1.metric('Total Assets', summary['Total Assets'])
        col2.metric('Failure Events', summary['Failure Events'])
        col3.metric('Avg Workload (%)', summary['Avg Workload (%)'])
        col4.metric('Avg Temp (C)', summary['Avg Temp (C)'])

        st.subheader('Failure Distribution')
        if 'Failure_Label' in df:
            dist = df.groupby(['Failure_Label']).size().reset_index(name='Count')
            fig = px.bar(
                dist,
                x='Failure_Label',
                y='Count',
                labels={'Failure_Label': 'Failure Label'},
                title='Failure Events Distribution'
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.write('No `Failure_Label` column found in the data.')

        st.subheader('Temperature vs. Workload')
        if {'Average_Operating_Temperature', 'Workload_Pct', 'Error_Log_Count'}.issubset(df.columns):
            fig2 = px.scatter(
                df,
                x='Average_Operating_Temperature',
                y='Workload_Pct',
                size='Error_Log_Count',
                color='Failure_Label' if 'Failure_Label' in df.columns else None,
                hover_data=['Device_ID', 'Error_Log_Count'],
                title='Operating Temperature vs. Workload'
            )
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.write('Required telemetry columns are not present in the data.')

       
        if 'DBSCAN_Cluster' in df.columns:
            st.markdown('---')
            st.subheader(' Unsupervised Learning: DBSCAN Clustering')
            st.write(
                "DBSCAN flags anomalies automatically based on data point density. "
                "Points isolated from the dense group are flagged as anomalies (**Cluster -1**)."
            )

            
            total_anomalies = int((df['Is_Anomaly'] == 1).sum()) if 'Is_Anomaly' in df.columns else int((df['DBSCAN_Cluster'] == -1).sum())
            unique_clusters = df['DBSCAN_Cluster'].nunique()
            # Don't count noise (-1) as a functional cluster
            total_clusters = unique_clusters - (1 if -1 in df['DBSCAN_Cluster'].values else 0)

            dbscan_col1, dbscan_col2 = st.columns(2)
            dbscan_col1.metric(label="DBSCAN Clusters Found", value=total_clusters)
            dbscan_col2.metric(label="DBSCAN Detected Anomalies", value=total_anomalies, delta="- Attention Needed" if total_anomalies > 0 else "Normal", delta_color="inverse")

            
            df['DBSCAN_Cluster_Str'] = df['DBSCAN_Cluster'].astype(str)

            color_map = {
                "-1": "#EF553B",  
                "0": "#636EFA",   
                "1": "#00CC96",   
                "2": "#AB63FA"    
            }

            fig_dbscan = px.scatter(
                df,
                x='Average_Operating_Temperature',
                y='Workload_Pct',
                size='Error_Log_Count' if 'Error_Log_Count' in df.columns else None,
                color='DBSCAN_Cluster_Str',
                color_discrete_map=color_map,
                hover_data=['Device_ID', 'DBSCAN_Cluster', 'Is_Anomaly'] if 'Is_Anomaly' in df.columns else ['Device_ID', 'DBSCAN_Cluster'],
                title='DBSCAN Cluster Map & Outlier Isolation',
                labels={'DBSCAN_Cluster_Str': 'Cluster Assignment'}
            )
            
            fig_dbscan.update_layout(
                template="plotly_dark",
                legend_title_text="Clusters (-1 = Anomaly)"
            )
            st.plotly_chart(fig_dbscan, use_container_width=True)
        # ==================================================================

        st.markdown('---')
        st.subheader('Raw Asset Data Sample')
        st.dataframe(df.head(20), use_container_width=True)

        st.markdown('---')
        st.write('Source: `data/dashboard_input.csv`. Regenerate with `python main.py` to refresh values.')


    with tab_bench:
        st.header('Model Benchmarking & Architecture Choice')
        processed_path = Path(__file__).parent / 'data' / 'processed_data.csv'
        if not processed_path.exists():
            st.warning('Processed data not found for benchmarking. Run `python main.py` to generate processed data.')
        else:
            @st.cache_data
            def compute_benchmarks(path: Path) -> pd.DataFrame:
                dfp = pd.read_csv(path)

                feature_cols = [
                    'Device_Age_Months',
                    'Average_Operating_Temperature',
                    'Error_Log_Count',
                    'Uptime_Hours_Since_Last_Reboot'
                ]

                results = []

                datasets = [
                    ('All Data', dfp)
                ]

                models = [
                    ('Linear Regression', LinearRegression()),
                    ('Decision Tree', DecisionTreeRegressor(random_state=42)),
                    ('Random Forest', RandomForestRegressor(n_estimators=100, random_state=42))
                ]

                for ds_name, dfi in datasets:
                    if len(dfi) < 10:
                        continue
                    X = dfi[feature_cols].values
                    y = dfi['Workload_Pct'].values
                    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                    for name, model in models:
                        model.fit(X_train, y_train)
                        y_pred = model.predict(X_test)
                        mae = mean_absolute_error(y_test, y_pred)
                        r2 = r2_score(y_test, y_pred)
                        rmse = np.sqrt(((y_test - y_pred) ** 2).mean())
                        results.append({
                            'Dataset': ds_name,
                            'Model': name,
                            'MAE': mae,
                            'RMSE': rmse,
                            'R2': r2
                        })

                return pd.DataFrame(results)

            bench_df = compute_benchmarks(processed_path)
            if bench_df.empty:
                st.write('Not enough data to run benchmarking comparisons.')
            else:
                display_df = bench_df.copy()
                display_df['MAE'] = display_df['MAE'].map('{:.4f}'.format)
                display_df['RMSE'] = display_df['RMSE'].map('{:.4f}'.format)
                display_df['R2'] = display_df['R2'].map('{:.4f}'.format)

                st.markdown('**Regression benchmarking (predicting `Workload_Pct`)**')
                st.table(display_df.set_index(['Dataset', 'Model']))

                fig_mae = px.bar(bench_df, x='Model', y='MAE', color='Dataset', barmode='group',
                                 title='MAE Comparison (lower is better)')
                fig_r2 = px.bar(bench_df, x='Model', y='R2', color='Dataset', barmode='group',
                                title='R2 Comparison (higher is better)')
                st.plotly_chart(fig_mae, use_container_width=True)
                st.plotly_chart(fig_r2, use_container_width=True)

                st.info('Random Forest remains a robust choice for non-linear telemetry and noisy signals.')


if __name__ == '__main__':
    main()
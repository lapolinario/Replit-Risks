import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, date
from utils.data_manager import DataManager

st.set_page_config(page_title="Data Input", page_icon="📊", layout="wide")

# Initialize session state
if 'data_manager' not in st.session_state:
    st.session_state.data_manager = DataManager()

st.title("📊 Project Data Input")
st.markdown("Enter construction project parameters and historical data for analysis.")

# Tabs for different input methods
tab1, tab2, tab3 = st.tabs(["➕ Add New Project", "📋 Bulk Upload", "📁 Current Data"])

with tab1:
    st.markdown("### New Project Entry")
    
    with st.form("project_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Project Information**")
            project_name = st.text_input("Project Name", placeholder="e.g., Downtown Office Complex")
            project_type = st.selectbox("Project Type", [
                "Commercial", "Residential", "Infrastructure", "Industrial", 
                "Healthcare", "Educational", "Mixed-use", "Other"
            ])
            location = st.text_input("Location", placeholder="City, State/Country")
            
            st.markdown("**Financial Parameters**")
            total_budget = st.number_input("Total Project Budget ($)", min_value=0, value=1000000, step=50000)
            contingency_budget = st.number_input("Contingency Budget ($)", min_value=0, value=int(total_budget * 0.1), step=10000)
            contingency_used = st.number_input("Contingency Actually Used ($)", min_value=0, value=0, step=1000)
        
        with col2:
            st.markdown("**Timeline & Team**")
            start_date = st.date_input("Project Start Date", value=date.today())
            planned_duration = st.number_input("Planned Duration (months)", min_value=1, value=12, step=1)
            actual_duration = st.number_input("Actual Duration (months)", min_value=0, value=0, step=1)
            team_size = st.number_input("Team Size", min_value=1, value=10, step=1)
            
            st.markdown("**Risk Factors**")
            weather_risk = st.slider("Weather Risk (1-10)", 1, 10, 5)
            complexity_risk = st.slider("Project Complexity (1-10)", 1, 10, 5)
            client_changes = st.slider("Client Change Frequency (1-10)", 1, 10, 5)
            supplier_risk = st.slider("Supplier Risk (1-10)", 1, 10, 5)
        
        # Project status
        project_status = st.selectbox("Project Status", [
            "Planning", "In Progress", "Completed", "On Hold", "Cancelled"
        ])
        
        # Additional notes
        notes = st.text_area("Additional Notes", placeholder="Any special considerations or notes about this project...")
        
        submitted = st.form_submit_button("Add Project", use_container_width=True)
        
        if submitted:
            # Calculate contingency used percentage
            contingency_used_percent = (contingency_used / contingency_budget * 100) if contingency_budget > 0 else 0
            
            # Create project data
            project_data = {
                'project_name': project_name,
                'project_type': project_type,
                'location': location,
                'total_budget': total_budget,
                'contingency_budget': contingency_budget,
                'contingency_used': contingency_used,
                'contingency_used_percent': contingency_used_percent,
                'start_date': start_date,
                'planned_duration': planned_duration,
                'actual_duration': actual_duration,
                'team_size': team_size,
                'weather_risk': weather_risk,
                'complexity_risk': complexity_risk,
                'client_changes': client_changes,
                'supplier_risk': supplier_risk,
                'project_status': project_status,
                'notes': notes,
                'created_date': datetime.now()
            }
            
            # Add to data manager
            st.session_state.data_manager.add_project(project_data)
            st.success("✅ Project added successfully!")
            st.rerun()

with tab2:
    st.markdown("### Bulk Data Upload")
    st.info("Upload a CSV file with multiple project records.")
    
    # Show expected format
    with st.expander("📋 Expected CSV Format"):
        sample_df = pd.DataFrame({
            'project_name': ['Sample Project 1', 'Sample Project 2'],
            'project_type': ['Commercial', 'Residential'],
            'location': ['New York, NY', 'Los Angeles, CA'],
            'total_budget': [1000000, 750000],
            'contingency_budget': [100000, 75000],
            'contingency_used': [85000, 60000],
            'planned_duration': [12, 8],
            'actual_duration': [14, 9],
            'team_size': [15, 8],
            'weather_risk': [6, 4],
            'complexity_risk': [7, 5],
            'client_changes': [5, 3],
            'supplier_risk': [4, 6],
            'project_status': ['Completed', 'Completed']
        })
        st.dataframe(sample_df)
    
    # File upload
    uploaded_file = st.file_uploader("Choose CSV file", type="csv")
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.success(f"✅ File loaded successfully! Found {len(df)} records.")
            
            # Preview data
            st.markdown("### Data Preview")
            st.dataframe(df.head())
            
            if st.button("Import Data", type="primary"):
                # Process and add data
                for _, row in df.iterrows():
                    contingency_used_percent = (row['contingency_used'] / row['contingency_budget'] * 100) if row['contingency_budget'] > 0 else 0
                    
                    project_data = {
                        'project_name': row.get('project_name', 'Unknown'),
                        'project_type': row.get('project_type', 'Other'),
                        'location': row.get('location', 'Unknown'),
                        'total_budget': row.get('total_budget', 0),
                        'contingency_budget': row.get('contingency_budget', 0),
                        'contingency_used': row.get('contingency_used', 0),
                        'contingency_used_percent': contingency_used_percent,
                        'start_date': datetime.now().date(),
                        'planned_duration': row.get('planned_duration', 12),
                        'actual_duration': row.get('actual_duration', 12),
                        'team_size': row.get('team_size', 10),
                        'weather_risk': row.get('weather_risk', 5),
                        'complexity_risk': row.get('complexity_risk', 5),
                        'client_changes': row.get('client_changes', 5),
                        'supplier_risk': row.get('supplier_risk', 5),
                        'project_status': row.get('project_status', 'Completed'),
                        'notes': row.get('notes', ''),
                        'created_date': datetime.now()
                    }
                    
                    st.session_state.data_manager.add_project(project_data)
                
                st.success(f"✅ Successfully imported {len(df)} projects!")
                st.rerun()
                
        except Exception as e:
            st.error(f"❌ Error reading file: {str(e)}")

with tab3:
    st.markdown("### Current Project Data")
    
    data = st.session_state.data_manager.get_historical_data()
    
    if len(data) > 0:
        # Display current data
        st.dataframe(data, use_container_width=True)
        
        # Data summary
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Projects", len(data))
        with col2:
            avg_contingency = data['contingency_used_percent'].mean()
            st.metric("Avg Contingency Used", f"{avg_contingency:.1f}%")
        with col3:
            completed_projects = len(data[data['project_status'] == 'Completed'])
            st.metric("Completed Projects", completed_projects)
        with col4:
            total_budget = data['total_budget'].sum()
            st.metric("Total Portfolio Value", f"${total_budget:,.0f}")
        
        # Export functionality
        st.markdown("### Export Data")
        csv = data.to_csv(index=False)
        st.download_button(
            label="📥 Download as CSV",
            data=csv,
            file_name=f"construction_projects_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv"
        )
        
        # Clear data option
        st.markdown("---")
        st.warning("⚠️ Danger Zone")
        if st.button("🗑️ Clear All Data", type="secondary"):
            if st.session_state.get('confirm_clear', False):
                st.session_state.data_manager.clear_data()
                st.session_state.confirm_clear = False
                st.success("✅ All data cleared!")
                st.rerun()
            else:
                st.session_state.confirm_clear = True
                st.error("Click again to confirm data deletion!")
    else:
        st.info("📝 No project data available. Add some projects using the forms above.")

# Navigation
st.markdown("---")
col1, col2 = st.columns(2)
with col1:
    if st.button("🏠 Back to Home"):
        st.switch_page("app.py")
with col2:
    if st.button("📈 View Analysis"):
        st.switch_page("pages/2_Historical_Analysis.py")

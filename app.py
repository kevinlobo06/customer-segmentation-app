# ============================================================
# Customer Segmentation App — KMeans Clustering
# ------------------------------------------------------------
# create environment for windows
# python -m venv myenv
# myenv\Scripts\activate
# pip install streamlit scikit-learn pandas numpy plotly
# ============================================================

import pickle
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ------------------------------------------------------------
# Page config
# ------------------------------------------------------------
st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="📊",
    layout="wide"
)

# ------------------------------------------------------------
# Load model and scaler
# ------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = pickle.load(open('kmeans_model.pkl', 'rb'))
    scaler = pickle.load(open('scaler.pkl', 'rb'))
    return model, scaler

model, scaler = load_artifacts()

FEATURES = ['annual_income', 'purchase_amount', 'purchase_frequency', 'loyalty_score']
FEATURE_LABELS = {
    'annual_income': 'Annual Income ($)',
    'purchase_amount': 'Purchase Amount ($)',
    'purchase_frequency': 'Purchase Frequency',
    'loyalty_score': 'Loyalty Score'
}

# ------------------------------------------------------------
# Derive cluster centers in ORIGINAL units, then rank them
# by an overall "value score" so labels are data-driven,
# not hardcoded guesses.
# ------------------------------------------------------------
centers_scaled = model.cluster_centers_
centers_original = scaler.inverse_transform(centers_scaled)

centers_df = pd.DataFrame(centers_original, columns=FEATURES)
centers_df.index.name = 'cluster'

# Composite "value score" = mean of the scaled center coordinates
# (since all 4 features point the same direction: higher = higher value)
value_score = centers_scaled.mean(axis=1)
ranked_clusters = np.argsort(value_score)  # ascending: low -> high

n_clusters = model.n_clusters
if n_clusters == 3:
    rank_to_name = {0: 'Low Value Customer', 1: 'Medium Value Customer', 2: 'High Value Customer'}
else:
    rank_to_name = {i: f'Segment {i+1}' for i in range(n_clusters)}

cluster_names = {}
for rank, cluster_id in enumerate(ranked_clusters):
    cluster_names[int(cluster_id)] = rank_to_name[rank]

centers_df['segment'] = centers_df.index.map(cluster_names)

# ------------------------------------------------------------
# Sidebar — inputs
# ------------------------------------------------------------
st.sidebar.header("Customer Profile Input")

annual_income = st.sidebar.number_input('Annual Income ($)', min_value=1000, max_value=500000, value=50000, step=1000)
purchase_amount = st.sidebar.number_input('Purchase Amount ($)', min_value=1.0, max_value=10000.0, value=500.0, step=10.0)
purchase_frequency = st.sidebar.number_input('Purchase Frequency (per year)', min_value=1, max_value=100, value=10)
loyalty_score = st.sidebar.number_input('Loyalty Score (1-10)', min_value=1.0, max_value=10.0, value=5.0, step=0.1)

predict_clicked = st.sidebar.button('🔍 Predict Segment', type='primary', use_container_width=True)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**About this app**\n\n"
    "This app uses a K-Means clustering model trained on customer "
    "transaction data to assign new customers to one of "
    f"{n_clusters} value-based segments. Segment labels are derived "
    "automatically from cluster centroids (ranked by overall value), "
    "not hardcoded."
)

# ------------------------------------------------------------
# Header
# ------------------------------------------------------------
st.title("📊 Customer Segmentation Dashboard")
st.markdown(
    "Predict a customer's value segment using a **K-Means clustering model**, "
    "and explore how segments differ across key behavioral features."
)

input_features = pd.DataFrame({
    'annual_income': [annual_income],
    'purchase_amount': [purchase_amount],
    'purchase_frequency': [purchase_frequency],
    'loyalty_score': [loyalty_score]
})

input_scaled = scaler.transform(input_features)

# ------------------------------------------------------------
# Tabs
# ------------------------------------------------------------
tab1, tab2, tab3 = st.tabs(["🔮 Prediction", "📈 Segment Profiles", "🧬 Cluster Visualization"])

# ============================================================
# TAB 1 — Prediction
# ============================================================
with tab1:
    col1, col2 = st.columns([1, 1.4])

    with col1:
        st.subheader("Input Summary")
        st.dataframe(
            input_features.rename(columns=FEATURE_LABELS).T.rename(columns={0: 'Value'}),
            use_container_width=True
        )

        if predict_clicked:
            prediction = model.predict(input_scaled)
            cluster = int(prediction[0])
            label = cluster_names.get(cluster, f'Cluster {cluster}')

            # distance to assigned center vs others -> simple confidence proxy
            distances = np.linalg.norm(centers_scaled - input_scaled, axis=1)
            order = np.argsort(distances)
            top_dist = distances[order[0]]
            second_dist = distances[order[1]] if len(order) > 1 else top_dist
            confidence = 1 - (top_dist / (top_dist + second_dist)) if (top_dist + second_dist) > 0 else 1.0

            st.success(f"**Predicted Segment:** {label}  \n*(Cluster {cluster})*")
            st.metric("Assignment Confidence (relative)", f"{confidence*100:.1f}%")

            st.session_state['prediction'] = {
                'cluster': cluster,
                'label': label,
                'confidence': confidence
            }
        else:
            st.info("Set the customer profile in the sidebar and click **Predict Segment**.")

    with col2:
        st.subheader("Where does this customer fall?")
        if predict_clicked:
            cluster = st.session_state['prediction']['cluster']

            # Radar chart: input vs assigned cluster center vs all cluster centers
            categories = [FEATURE_LABELS[f] for f in FEATURES]

            # Normalize using scaler range for fair radar comparison (0-1 scale)
            all_vals = np.vstack([centers_original, input_features.values])
            mins = all_vals.min(axis=0)
            maxs = all_vals.max(axis=0)
            ranges = np.where((maxs - mins) == 0, 1, maxs - mins)

            input_norm = (input_features.values[0] - mins) / ranges
            center_norm = (centers_original[cluster] - mins) / ranges

            fig = go.Figure()
            fig.add_trace(go.Scatterpolar(
                r=np.append(center_norm, center_norm[0]),
                theta=categories + [categories[0]],
                fill='toself',
                name=f"{cluster_names[cluster]} (avg)",
                line=dict(color='#636EFA')
            ))
            fig.add_trace(go.Scatterpolar(
                r=np.append(input_norm, input_norm[0]),
                theta=categories + [categories[0]],
                fill='toself',
                name="This Customer",
                line=dict(color='#EF553B')
            ))
            fig.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                showlegend=True,
                title="Customer vs. Segment Average (normalized)",
                height=420
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.empty()

# ============================================================
# TAB 2 — Segment Profiles
# ============================================================
with tab2:
    st.subheader("Cluster Centroids (Original Units)")
    display_df = centers_df[['segment'] + FEATURES].rename(columns=FEATURE_LABELS)
    st.dataframe(display_df.style.format({v: "{:.2f}" for v in FEATURE_LABELS.values()}), use_container_width=True)

    st.subheader("Feature Comparison Across Segments")
    melt_df = centers_df.reset_index().melt(
        id_vars=['cluster', 'segment'],
        value_vars=FEATURES,
        var_name='feature',
        value_name='value'
    )
    melt_df['feature'] = melt_df['feature'].map(FEATURE_LABELS)

    fig_bar = px.bar(
        melt_df, x='feature', y='value', color='segment',
        barmode='group',
        title="Average Feature Values by Segment",
        labels={'value': 'Average Value', 'feature': 'Feature'}
    )
    fig_bar.update_layout(height=450)
    st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown("""
    **How to read this:** Each bar group shows how the average customer in a
    segment compares across income, spending, purchase frequency, and loyalty.
    Segments are ranked and labeled automatically based on a composite value
    score derived from the cluster centroids — so "High Value" always reflects
    the cluster with the highest average values across all four features.
    """)

# ============================================================
# TAB 3 — Cluster Visualization
# ============================================================
with tab3:
    st.subheader("2D Projection of Customer Segments")

    st.markdown(
        "Since the model uses 4 features, we project the cluster centers onto "
        "two of them at a time for visualization. Select axes below:"
    )

    col_a, col_b = st.columns(2)
    with col_a:
        x_feat = st.selectbox("X-axis feature", FEATURES, index=0, format_func=lambda f: FEATURE_LABELS[f])
    with col_b:
        y_feat = st.selectbox("Y-axis feature", FEATURES, index=1, format_func=lambda f: FEATURE_LABELS[f])

    plot_df = centers_df.reset_index()

    fig_scatter = px.scatter(
        plot_df, x=x_feat, y=y_feat, color='segment',
        size=[40]*len(plot_df), text='segment',
        labels={x_feat: FEATURE_LABELS[x_feat], y_feat: FEATURE_LABELS[y_feat]},
        title=f"Cluster Centers: {FEATURE_LABELS[x_feat]} vs {FEATURE_LABELS[y_feat]}"
    )
    fig_scatter.update_traces(textposition='top center', marker=dict(line=dict(width=1, color='white')))

    if predict_clicked:
        cluster = st.session_state['prediction']['cluster']
        fig_scatter.add_trace(go.Scatter(
            x=[input_features[x_feat].values[0]],
            y=[input_features[y_feat].values[0]],
            mode='markers+text',
            marker=dict(symbol='star', size=18, color='black'),
            text=['This Customer'],
            textposition='bottom center',
            name='This Customer'
        ))

    fig_scatter.update_layout(height=500)
    st.plotly_chart(fig_scatter, use_container_width=True)

    st.caption(
        "Note: this view shows cluster **centroids** (and the current input, if predicted), "
        "not the full training dataset, since raw training data isn't bundled with this app."
    )

# ------------------------------------------------------------
# Footer
# ------------------------------------------------------------
st.markdown("---")
st.caption(
    "Built with Streamlit, scikit-learn, and Plotly · "
    f"Model: KMeans (k={n_clusters}) · Features: " + ", ".join(FEATURE_LABELS.values())
)

#!/usr/bin/env python3
"""
Customer Segmentation with Clustering - Beginner AI Project

This project demonstrates unsupervised learning techniques for customer segmentation
using K-Means clustering, data visualization, and business insight generation.

Author: AI Learning Assistant
Project: Beginner AI Projects Series
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, calinski_harabasz_score
from sklearn.manifold import TSNE
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class CustomerSegmentation:
    """
    Customer Segmentation Analysis using K-Means Clustering
    
    This class implements a complete customer segmentation pipeline including:
    - Data generation and preprocessing
    - Clustering analysis with optimal cluster selection
    - Visualization and business insights
    """
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        np.random.seed(random_state)
        
        self.data = None
        self.features_scaled = None
        self.clusters = None
        self.cluster_model = None
        self.scaler = StandardScaler()
        
    def generate_customer_data(self, n_customers=1000):
        """Generate realistic customer data for segmentation analysis"""
        
        print("🛍️ Generating Customer Dataset...")
        print("=" * 40)
        
        # Define customer segments with different characteristics
        segments = {
            'Budget Shoppers': {
                'proportion': 0.35,
                'age_range': (18, 35),
                'income_range': (25000, 45000),
                'spending_range': (500, 2000),
                'frequency_range': (2, 8)
            },
            'Regular Customers': {
                'proportion': 0.45,
                'age_range': (25, 55),
                'income_range': (40000, 75000),
                'spending_range': (1500, 4500),
                'frequency_range': (6, 20)
            },
            'Premium Customers': {
                'proportion': 0.20,
                'age_range': (30, 65),
                'income_range': (60000, 150000),
                'spending_range': (3000, 12000),
                'frequency_range': (12, 50)
            }
        }
        
        customers = []
        customer_id = 1
        
        for segment_name, params in segments.items():
            n_segment = int(n_customers * params['proportion'])
            
            for _ in range(n_segment):
                # Generate customer attributes with some noise
                age = np.random.randint(*params['age_range'])
                income = np.random.uniform(*params['income_range'])
                annual_spending = np.random.uniform(*params['spending_range'])
                purchase_frequency = np.random.randint(*params['frequency_range'])
                
                # Add some correlation between income and spending
                annual_spending *= (1 + (income - 50000) / 100000 * 0.5)
                annual_spending = max(annual_spending, 100)  # Minimum spending
                
                # Calculate additional features
                recency_days = np.random.exponential(30)  # Days since last purchase
                avg_order_value = annual_spending / purchase_frequency if purchase_frequency > 0 else 0
                
                # Categorical features
                gender = np.random.choice(['M', 'F'])
                region = np.random.choice(['North', 'South', 'East', 'West'], 
                                        p=[0.3, 0.25, 0.25, 0.2])
                preferred_category = np.random.choice([
                    'Electronics', 'Clothing', 'Home', 'Books', 'Sports'
                ])
                
                customers.append({
                    'CustomerID': customer_id,
                    'Age': age,
                    'Gender': gender,
                    'Income': income,
                    'Annual_Spending': annual_spending,
                    'Purchase_Frequency': purchase_frequency,
                    'Recency_Days': min(recency_days, 365),  # Cap at 1 year
                    'Avg_Order_Value': avg_order_value,
                    'Region': region,
                    'Preferred_Category': preferred_category,
                    'True_Segment': segment_name  # For validation
                })
                
                customer_id += 1
        
        self.data = pd.DataFrame(customers)
        
        print(f"✅ Generated {len(self.data)} customer records")
        print(f"   Age range: {self.data['Age'].min()}-{self.data['Age'].max()}")
        print(f"   Income range: ${self.data['Income'].min():,.0f}-${self.data['Income'].max():,.0f}")
        print(f"   Spending range: ${self.data['Annual_Spending'].min():,.0f}-${self.data['Annual_Spending'].max():,.0f}")
        
        return self.data
    
    def explore_data(self):
        """Perform exploratory data analysis"""
        
        print("\n📊 Exploratory Data Analysis")
        print("=" * 30)
        
        # Basic statistics
        print("\nDataset Overview:")
        print(f"  Shape: {self.data.shape}")
        print(f"  Missing values: {self.data.isnull().sum().sum()}")
        
        # Display sample data
        print("\nSample Data:")
        print(self.data.head())
        
        # Statistical summary
        print("\nNumerical Features Summary:")
        numerical_cols = ['Age', 'Income', 'Annual_Spending', 'Purchase_Frequency', 'Recency_Days', 'Avg_Order_Value']
        print(self.data[numerical_cols].describe())
        
        # Create visualizations
        self._create_eda_plots()
        
        return self.data[numerical_cols].describe()
    
    def _create_eda_plots(self):
        """Create exploratory data analysis plots"""
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.ravel()
        
        # 1. Age distribution
        axes[0].hist(self.data['Age'], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        axes[0].set_title('Age Distribution')
        axes[0].set_xlabel('Age')
        axes[0].set_ylabel('Frequency')
        
        # 2. Income vs Spending
        scatter = axes[1].scatter(self.data['Income'], self.data['Annual_Spending'], 
                                alpha=0.6, c=self.data['Age'], cmap='viridis')
        axes[1].set_xlabel('Income ($)')
        axes[1].set_ylabel('Annual Spending ($)')
        axes[1].set_title('Income vs Annual Spending (colored by Age)')
        plt.colorbar(scatter, ax=axes[1])
        
        # 3. Purchase frequency distribution
        axes[2].hist(self.data['Purchase_Frequency'], bins=15, alpha=0.7, color='lightgreen', edgecolor='black')
        axes[2].set_title('Purchase Frequency Distribution')
        axes[2].set_xlabel('Number of Purchases per Year')
        axes[2].set_ylabel('Frequency')
        
        # 4. Recency distribution
        axes[3].hist(self.data['Recency_Days'], bins=20, alpha=0.7, color='orange', edgecolor='black')
        axes[3].set_title('Recency Distribution')
        axes[3].set_xlabel('Days Since Last Purchase')
        axes[3].set_ylabel('Frequency')
        
        # 5. Gender distribution
        gender_counts = self.data['Gender'].value_counts()
        axes[4].bar(gender_counts.index, gender_counts.values, alpha=0.7, color=['lightcoral', 'lightblue'])
        axes[4].set_title('Gender Distribution')
        axes[4].set_xlabel('Gender')
        axes[4].set_ylabel('Count')
        
        # 6. Region distribution
        region_counts = self.data['Region'].value_counts()
        axes[5].bar(region_counts.index, region_counts.values, alpha=0.7, color='gold')
        axes[5].set_title('Regional Distribution')
        axes[5].set_xlabel('Region')
        axes[5].set_ylabel('Count')
        axes[5].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.show()
    
    def prepare_features(self):
        """Prepare features for clustering"""
        
        print("\n🔧 Feature Engineering and Preprocessing")
        print("=" * 40)
        
        # Select numerical features for clustering
        feature_columns = ['Age', 'Income', 'Annual_Spending', 'Purchase_Frequency', 'Recency_Days', 'Avg_Order_Value']
        
        # Create RFM features (Recency, Frequency, Monetary)
        self.data['RFM_Recency'] = self.data['Recency_Days']
        self.data['RFM_Frequency'] = self.data['Purchase_Frequency']
        self.data['RFM_Monetary'] = self.data['Annual_Spending']
        
        # Create additional derived features
        self.data['Spending_Income_Ratio'] = self.data['Annual_Spending'] / self.data['Income']
        self.data['Customer_Lifetime_Value'] = self.data['Annual_Spending'] * (365 / (self.data['Recency_Days'] + 1))
        
        # Final feature set
        feature_columns_extended = feature_columns + ['Spending_Income_Ratio', 'Customer_Lifetime_Value']
        
        # Handle any infinite values
        self.data = self.data.replace([np.inf, -np.inf], np.nan)
        self.data = self.data.fillna(self.data.median())
        
        # Scale features
        features_raw = self.data[feature_columns_extended]
        self.features_scaled = self.scaler.fit_transform(features_raw)
        
        print(f"✅ Prepared {len(feature_columns_extended)} features for clustering:")
        for i, col in enumerate(feature_columns_extended):
            print(f"   {i+1}. {col}")
        
        print(f"\nFeature matrix shape: {self.features_scaled.shape}")
        
        return self.features_scaled, feature_columns_extended
    
    def find_optimal_clusters(self, max_clusters=10):
        """Find optimal number of clusters using multiple methods"""
        
        print("\n🎯 Finding Optimal Number of Clusters")
        print("=" * 40)
        
        # Prepare data if not already done
        if self.features_scaled is None:
            self.prepare_features()
        
        # Calculate metrics for different cluster numbers
        cluster_range = range(2, max_clusters + 1)
        inertias = []
        silhouette_scores = []
        calinski_scores = []
        
        for n_clusters in cluster_range:
            # Fit K-Means
            kmeans = KMeans(n_clusters=n_clusters, random_state=self.random_state, n_init=10)
            cluster_labels = kmeans.fit_predict(self.features_scaled)
            
            # Calculate metrics
            inertias.append(kmeans.inertia_)
            silhouette_scores.append(silhouette_score(self.features_scaled, cluster_labels))
            calinski_scores.append(calinski_harabasz_score(self.features_scaled, cluster_labels))
        
        # Plot evaluation metrics
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # Elbow plot
        axes[0].plot(cluster_range, inertias, 'bo-', linewidth=2, markersize=8)
        axes[0].set_xlabel('Number of Clusters')
        axes[0].set_ylabel('Inertia (Within-cluster Sum of Squares)')
        axes[0].set_title('Elbow Method for Optimal Clusters')
        axes[0].grid(True, alpha=0.3)
        
        # Silhouette score plot
        axes[1].plot(cluster_range, silhouette_scores, 'ro-', linewidth=2, markersize=8)
        axes[1].set_xlabel('Number of Clusters')
        axes[1].set_ylabel('Silhouette Score')
        axes[1].set_title('Silhouette Score vs Number of Clusters')
        axes[1].grid(True, alpha=0.3)
        
        # Calinski-Harabasz score plot
        axes[2].plot(cluster_range, calinski_scores, 'go-', linewidth=2, markersize=8)
        axes[2].set_xlabel('Number of Clusters')
        axes[2].set_ylabel('Calinski-Harabasz Score')
        axes[2].set_title('Calinski-Harabasz Score vs Number of Clusters')
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # Find optimal number of clusters
        # Use silhouette score as primary metric
        optimal_clusters = cluster_range[np.argmax(silhouette_scores)]
        
        print(f"\n📊 Cluster Evaluation Results:")
        for i, n_clusters in enumerate(cluster_range):
            print(f"   {n_clusters} clusters: Silhouette={silhouette_scores[i]:.3f}, "
                  f"Calinski-Harabasz={calinski_scores[i]:.1f}, Inertia={inertias[i]:.1f}")
        
        print(f"\n🎯 Recommended number of clusters: {optimal_clusters}")
        print(f"   Best silhouette score: {max(silhouette_scores):.3f}")
        
        return optimal_clusters, {
            'inertias': inertias,
            'silhouette_scores': silhouette_scores,
            'calinski_scores': calinski_scores
        }
    
    def perform_clustering(self, n_clusters=None):
        """Perform K-Means clustering"""
        
        print(f"\n🔄 Performing K-Means Clustering")
        print("=" * 35)
        
        # Use optimal clusters if not specified
        if n_clusters is None:
            n_clusters, _ = self.find_optimal_clusters()
        
        # Prepare features if not already done
        if self.features_scaled is None:
            self.prepare_features()
        
        # Fit K-Means
        self.cluster_model = KMeans(n_clusters=n_clusters, random_state=self.random_state, n_init=10)
        self.clusters = self.cluster_model.fit_predict(self.features_scaled)
        
        # Add cluster labels to data
        self.data['Cluster'] = self.clusters
        
        # Calculate clustering metrics
        silhouette_avg = silhouette_score(self.features_scaled, self.clusters)
        calinski_score = calinski_harabasz_score(self.features_scaled, self.clusters)
        
        print(f"✅ Clustering completed with {n_clusters} clusters")
        print(f"   Silhouette Score: {silhouette_avg:.3f}")
        print(f"   Calinski-Harabasz Score: {calinski_score:.1f}")
        print(f"   Inertia: {self.cluster_model.inertia_:.1f}")
        
        # Display cluster sizes
        cluster_sizes = pd.Series(self.clusters).value_counts().sort_index()
        print(f"\n📊 Cluster Sizes:")
        for cluster, size in cluster_sizes.items():
            percentage = (size / len(self.clusters)) * 100
            print(f"   Cluster {cluster}: {size} customers ({percentage:.1f}%)")
        
        return self.clusters
    
    def analyze_clusters(self):
        """Analyze and interpret cluster characteristics"""
        
        print("\n🔍 Cluster Analysis and Business Insights")
        print("=" * 45)
        
        if self.clusters is None:
            self.perform_clustering()
        
        # Calculate cluster statistics
        numerical_cols = ['Age', 'Income', 'Annual_Spending', 'Purchase_Frequency', 'Recency_Days', 'Avg_Order_Value']
        cluster_stats = self.data.groupby('Cluster')[numerical_cols].agg(['mean', 'std']).round(2)
        
        # Display cluster characteristics
        print("\n📈 Cluster Characteristics:")
        for cluster in sorted(self.data['Cluster'].unique()):
            cluster_data = self.data[self.data['Cluster'] == cluster]
            print(f"\n🎯 Cluster {cluster} ({len(cluster_data)} customers):")
            print(f"   Average Age: {cluster_data['Age'].mean():.1f} years")
            print(f"   Average Income: ${cluster_data['Income'].mean():,.0f}")
            print(f"   Average Annual Spending: ${cluster_data['Annual_Spending'].mean():,.0f}")
            print(f"   Average Purchase Frequency: {cluster_data['Purchase_Frequency'].mean():.1f} times/year")
            print(f"   Average Recency: {cluster_data['Recency_Days'].mean():.1f} days")
            print(f"   Average Order Value: ${cluster_data['Avg_Order_Value'].mean():,.0f}")
            
            # Most common categorical features
            most_common_gender = cluster_data['Gender'].mode().iloc[0]
            most_common_region = cluster_data['Region'].mode().iloc[0]
            most_common_category = cluster_data['Preferred_Category'].mode().iloc[0]
            
            print(f"   Most common gender: {most_common_gender}")
            print(f"   Most common region: {most_common_region}")
            print(f"   Most preferred category: {most_common_category}")
        
        return cluster_stats
    
    def visualize_clusters(self):
        """Create comprehensive cluster visualizations"""
        
        print("\n📊 Creating Cluster Visualizations")
        print("=" * 35)
        
        if self.clusters is None:
            self.perform_clustering()
        
        # 1. PCA visualization
        pca = PCA(n_components=2, random_state=self.random_state)
        features_pca = pca.fit_transform(self.features_scaled)
        
        # 2. t-SNE visualization
        tsne = TSNE(n_components=2, random_state=self.random_state, perplexity=30)
        features_tsne = tsne.fit_transform(self.features_scaled)
        
        # Create visualizations
        fig, axes = plt.subplots(2, 3, figsize=(20, 14))
        
        # PCA plot
        scatter = axes[0, 0].scatter(features_pca[:, 0], features_pca[:, 1], 
                                   c=self.clusters, cmap='viridis', alpha=0.6)
        axes[0, 0].set_xlabel(f'First PC (explained variance: {pca.explained_variance_ratio_[0]:.2%})')
        axes[0, 0].set_ylabel(f'Second PC (explained variance: {pca.explained_variance_ratio_[1]:.2%})')
        axes[0, 0].set_title('Clusters in PCA Space')
        plt.colorbar(scatter, ax=axes[0, 0])
        
        # t-SNE plot
        scatter = axes[0, 1].scatter(features_tsne[:, 0], features_tsne[:, 1], 
                                   c=self.clusters, cmap='viridis', alpha=0.6)
        axes[0, 1].set_xlabel('t-SNE Component 1')
        axes[0, 1].set_ylabel('t-SNE Component 2')
        axes[0, 1].set_title('Clusters in t-SNE Space')
        plt.colorbar(scatter, ax=axes[0, 1])
        
        # Income vs Spending colored by clusters
        scatter = axes[0, 2].scatter(self.data['Income'], self.data['Annual_Spending'], 
                                   c=self.clusters, cmap='viridis', alpha=0.6)
        axes[0, 2].set_xlabel('Income ($)')
        axes[0, 2].set_ylabel('Annual Spending ($)')
        axes[0, 2].set_title('Income vs Spending by Cluster')
        plt.colorbar(scatter, ax=axes[0, 2])
        
        # Cluster size distribution
        cluster_sizes = pd.Series(self.clusters).value_counts().sort_index()
        bars = axes[1, 0].bar(cluster_sizes.index, cluster_sizes.values, 
                            color=plt.cm.viridis(np.linspace(0, 1, len(cluster_sizes))))
        axes[1, 0].set_xlabel('Cluster')
        axes[1, 0].set_ylabel('Number of Customers')
        axes[1, 0].set_title('Cluster Size Distribution')
        
        # Add value labels on bars
        for bar, size in zip(bars, cluster_sizes.values):
            axes[1, 0].text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                          f'{size}', ha='center', va='bottom')
        
        # Feature importance (cluster centers)
        feature_names = ['Age', 'Income', 'Spending', 'Frequency', 'Recency', 'AOV', 'Spend_Ratio', 'CLV']
        cluster_centers = self.cluster_model.cluster_centers_
        
        for i, center in enumerate(cluster_centers):
            axes[1, 1].plot(range(len(center)), center, 'o-', 
                          label=f'Cluster {i}', linewidth=2, markersize=6)
        
        axes[1, 1].set_xlabel('Feature Index')
        axes[1, 1].set_ylabel('Standardized Value')
        axes[1, 1].set_title('Cluster Centers (Feature Profiles)')
        axes[1, 1].set_xticks(range(len(feature_names)))
        axes[1, 1].set_xticklabels(feature_names, rotation=45)
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        # Average spending by cluster
        avg_spending = self.data.groupby('Cluster')['Annual_Spending'].mean()
        bars = axes[1, 2].bar(avg_spending.index, avg_spending.values,
                            color=plt.cm.viridis(np.linspace(0, 1, len(avg_spending))))
        axes[1, 2].set_xlabel('Cluster')
        axes[1, 2].set_ylabel('Average Annual Spending ($)')
        axes[1, 2].set_title('Average Spending by Cluster')
        
        # Add value labels on bars
        for bar, spending in zip(bars, avg_spending.values):
            axes[1, 2].text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                          f'${spending:,.0f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.show()
    
    def generate_business_insights(self):
        """Generate actionable business insights from clustering results"""
        
        print("\n💼 Business Insights and Recommendations")
        print("=" * 45)
        
        if self.clusters is None:
            self.perform_clustering()
        
        # Analyze each cluster
        insights = {}
        
        for cluster in sorted(self.data['Cluster'].unique()):
            cluster_data = self.data[self.data['Cluster'] == cluster]
            
            # Calculate key metrics
            avg_income = cluster_data['Income'].mean()
            avg_spending = cluster_data['Annual_Spending'].mean()
            avg_frequency = cluster_data['Purchase_Frequency'].mean()
            avg_recency = cluster_data['Recency_Days'].mean()
            spending_ratio = cluster_data['Spending_Income_Ratio'].mean()
            
            # Determine cluster profile
            if avg_spending < 2000 and avg_income < 50000:
                profile = "Budget-Conscious Shoppers"
                recommendations = [
                    "Offer discount campaigns and value bundles",
                    "Promote affordable product lines",
                    "Use price-based marketing messages",
                    "Focus on email marketing to reduce costs"
                ]
            elif avg_spending >= 2000 and avg_spending < 5000:
                profile = "Regular Value Customers"
                recommendations = [
                    "Implement loyalty programs with points/rewards",
                    "Send personalized product recommendations",
                    "Offer exclusive member discounts",
                    "Focus on retention through consistent engagement"
                ]
            else:
                profile = "Premium High-Value Customers"
                recommendations = [
                    "Provide VIP customer service and exclusive access",
                    "Offer premium products and early releases",
                    "Create personalized shopping experiences",
                    "Focus on relationship building and white-glove service"
                ]
            
            insights[cluster] = {
                'profile': profile,
                'size': len(cluster_data),
                'percentage': len(cluster_data) / len(self.data) * 100,
                'avg_income': avg_income,
                'avg_spending': avg_spending,
                'avg_frequency': avg_frequency,
                'avg_recency': avg_recency,
                'spending_ratio': spending_ratio,
                'recommendations': recommendations
            }
        
        # Display insights
        for cluster, info in insights.items():
            print(f"\n🎯 Cluster {cluster}: {info['profile']}")
            print(f"   Size: {info['size']} customers ({info['percentage']:.1f}% of total)")
            print(f"   Average Income: ${info['avg_income']:,.0f}")
            print(f"   Average Annual Spending: ${info['avg_spending']:,.0f}")
            print(f"   Purchase Frequency: {info['avg_frequency']:.1f} times/year")
            print(f"   Average Recency: {info['avg_recency']:.1f} days")
            print(f"   Spending/Income Ratio: {info['spending_ratio']:.1%}")
            
            print(f"\n   📈 Marketing Recommendations:")
            for i, rec in enumerate(info['recommendations'], 1):
                print(f"      {i}. {rec}")
        
        # Overall business summary
        total_revenue = self.data['Annual_Spending'].sum()
        cluster_revenues = self.data.groupby('Cluster')['Annual_Spending'].sum()
        
        print(f"\n💰 Revenue Analysis:")
        print(f"   Total Annual Revenue: ${total_revenue:,.0f}")
        for cluster in sorted(cluster_revenues.index):
            revenue = cluster_revenues[cluster]
            percentage = revenue / total_revenue * 100
            print(f"   Cluster {cluster} Revenue: ${revenue:,.0f} ({percentage:.1f}%)")
        
        return insights
    
    def run_complete_analysis(self):
        """Run the complete customer segmentation analysis"""
        
        print("🛍️ Customer Segmentation Analysis")
        print("Complete Unsupervised Learning Project")
        print("=" * 50)
        
        # Step 1: Generate and explore data
        self.generate_customer_data()
        self.explore_data()
        
        # Step 2: Prepare features
        self.prepare_features()
        
        # Step 3: Find optimal clusters and perform clustering
        self.perform_clustering()
        
        # Step 4: Analyze clusters
        cluster_stats = self.analyze_clusters()
        
        # Step 5: Visualize results
        self.visualize_clusters()
        
        # Step 6: Generate business insights
        insights = self.generate_business_insights()
        
        print("\n✅ Customer Segmentation Analysis Complete!")
        print("   📊 Check the generated visualizations above")
        print("   📈 Review the cluster characteristics and business insights")
        print("   🎯 Apply the marketing recommendations to improve customer engagement")
        
        return {
            'data': self.data,
            'clusters': self.clusters,
            'model': self.cluster_model,
            'insights': insights,
            'cluster_stats': cluster_stats
        }

def main():
    """Main function to run the customer segmentation project"""
    
    print("🚀 Starting Customer Segmentation Project")
    print("Beginner AI Project - Unsupervised Learning")
    print("=" * 50)
    
    # Initialize the segmentation system
    segmentation = CustomerSegmentation(random_state=42)
    
    # Run complete analysis
    results = segmentation.run_complete_analysis()
    
    print(f"\n🎓 Project Learning Summary:")
    print(f"   ✅ Generated realistic customer dataset")
    print(f"   ✅ Performed exploratory data analysis")
    print(f"   ✅ Applied K-Means clustering algorithm")
    print(f"   ✅ Evaluated clustering quality with multiple metrics")
    print(f"   ✅ Visualized clusters using PCA and t-SNE")
    print(f"   ✅ Generated actionable business insights")
    
    return segmentation, results

if __name__ == "__main__":
    segmentation_system, analysis_results = main()
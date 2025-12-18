import numpy as np
import pandas as pd 
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

#Data Load karen
df = pd.read_csv('sales_data.csv')
df['date'] = pd.to_datetime(df['date'])

# Data load karein
print("Price Elasticity analysis using log-log regression model")
print("="*60)

# Har SKU ke liye elasticity calculate karein
skus = df['sku_id'].unique()
print("Total skus:", len(skus))
print(f"SKUs IDS:{skus}")

# Results store karne ke liye dictionary banayein
elasticity_results = {}

#Har skus per loop chalayein
for sku in skus:
    print(f"\n{'='*50}")
    print(f"Analyzing SKU: {sku}")
    print(f"{'='*50 }")

    # Current SKU ka data alag karein
    sku_data = df[df['sku_id']==sku].copy()

    # Data quality check karein
    if len(sku_data) < 10:
        print(f"SKU {sku}mein data points kam hain. ({len(sku_data)}) records. skipping...")
        continue
    # Log-Log regression ke liye variables banayein
    # Q = Demand, P = Price
    sku_data = sku_data.dropna() # Missing values hataayein

    # Log transformation apply karein
    sku_data['log_price'] = np.log(sku_data['our_price'])
    sku_data['log_demand'] = np.log(sku_data['demand'])

     # Features aur target variable banayein
    X = sku_data[['log_price']]  # Independent variable (Price)
    y = sku_data['log_demand']   # Dependent variable (Demand)

    # Linear regression model banayein
    model = LinearRegression()
    model.fit(X,y)

    # Predictions banayein
    y_pred = model.predict(X)

    # Elasticity coefficient (beta) nikalain
    elasticity = model.coef_[0]

    # Model performance check karein
    r_squared = r2_score(y, y_pred)

    # Confidence interval calculate karein (simple method)
    n = len(X)
    standard_error = standard_error = np.sqrt(np.sum((y - y_pred)**2) / (n - 2)) / np.sqrt(np.sum((X['log_price'] - X['log_price'].mean())**2))
    confidence_interval = [elasticity - 1.96 * standard_error, # elasticity, upper bound
                            elasticity + 1.96 * standard_error] # elasticity, lower bound
    
    # Results store karein
    elasticity_results[sku] = {
        'elasticity': elasticity,
        'r_squared': r_squared,
        'confidence_interval_lower': confidence_interval[0], # lower bound
        'confidence_interval_upper': confidence_interval[1],  # upper bound
        'data_points':n,
        'category': sku_data['category'].iloc[0] #product category
    }

    # Results print karein
    print(f"SKU: {sku} Results: ")
    print(f" Category: {sku_data['category'].iloc[0]}")
    print(f" Data Points: {n}")
    print(f' elasticity (beta): {elasticity:.4f}')
    print(f' R-squared: {r_squared:.4f}')
    print(f'95% Confidence Interval: [{confidence_interval[0]:.4f}, {confidence_interval[1]:.4f}]')

    # Elasticity type batayein
    if abs(elasticity) < 1:
        print(f"Elasticity Demand (beta > 1)")
        print(" price change se demand mein kam change aata hai.")

    else:
        print(f"INELASTIC DEMAND (|β| < 1)")
        print(f"Price change ka demand par limited effect hoga")
    
    # Visualization plot banayein
    plt.figure(figsize=(10, 6))
    
    # Scatter plot - Actual data points
    plt.scatter(sku_data['our_price'],sku_data['demand'], alpha=0.6, label='Actual Data', color='blue')

    # Regression line banayein
    price_range = np.linspace(sku_data['our_price'].min(),sku_data['our_price'].max(),100)
    log_price_range = np.log(price_range)
    predicted_log_demand = model.predict(log_price_range.reshape(-1,1))
    predicted_demand = np.exp(predicted_log_demand)

    plt.plot(price_range, predicted_demand, color='red', linewidth=2, label=f'Elasticity Curve (β = {elasticity:.3f})')
    plt.xlabel('Price(our_price)') #x-labels ka metlb hy price 
    plt.ylabel('Demand') #y-labels ka metlb hy demand
    plt.title(f'SKU: {sku}- price elasticity of demand \n' f'Elasticity: {elasticity:.3f}, R²: {r_squared:.3f}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

# ==================== FINAL SUMMARY ====================
print("\n"+"="*70)
print("Final Summary of Price Elasticity Analysis")
print("="*70)

# Results ko DataFrame mein convert karein
results_df = pd.DataFrame.from_dict(elasticity_results, orient='index')
results_df = results_df.reset_index().rename(columns={'index':'sku_id'})

# Elasticity ke hisab se sort karein
results_df = results_df.sort_values(by='elasticity')

#Summary print karein
print("\n sku wise elasticity results:")
for _, row in results_df.iterrows():
    elasticity_type = "Elastic" if abs(row['elasticity']) > 1 else "Inelastic"
    print(f"SKU: {row['sku_id']}, ({row['catgory']}): {row['elasticity']:.3f} ({elasticity_type})")

# Overall statistics
print(f"\n📈 OVERALL STATISTICS:")
print(f"Total SKUs analyzed: {len(results_df)}")
print(f"Average Elasticity: {results_df['elasticity'].mean():.3f}")
print(f"Most Elastic SKU: {results_df['elasticity'].min():.3f}")
print(f"Least Elastic SKU: {results_df['elasticity'].max():.3f}")

# Elastic vs Inelastic count
elastic_count = len(results_df[abs(results_df['elasticity'])>1])
inelastic_count = len(results_df[abs(results_df['elasticity'])<=1])

print(f"\n ELASTICITY DISTRIBUTION:")
print(f"Elastic SKUs (|β| > 1): {elastic_count}")
print(f"Inelastic SKUs (|β| ≤ 1): {inelastic_count}")

# Visualization - Elasticity comparison chart
plt.figure(figsize=(12, 6))

#Bar plot - elasticity banayein
plt.subplot(1,2,1)
colors = ['red' if abs(x)>1 else 'blue' for x in results_df['elasticity']]
plt.bar(range(len(results_df)), results_df['elasticity'], color=colors , alpha=0.7)
plt.axhline(y=-1, color='black', linestyle='--', alpha=0.5, label='Elastic Threshold (-1)')
plt.axhline(y=1, color='gray', linestyle='-', alpha=0.3)
plt.xlabel('SKUs')
plt.ylabel('Elasticity (β)')
plt.title('SKU-wise Price Elasticity of Demand')
plt.legend()

# Scatter plot - Elasticity vs R-squared
plt.subplot(1, 2, 2)
plt.scatter(results_df['elasticity'], results_df['r_squared'], 
            c=results_df['r_squared'], cmap='viridis', alpha=0.7)
plt.axvline(x=-1, color='red', linestyle='--', alpha=0.5, label='Elasticity = -1')
plt.xlabel('Price Elasticity (β)')
plt.ylabel('R-squared')
plt.title('Elasticity vs Model Fit')
plt.colorbar(label='R-squared')
plt.legend()

plt.tight_layout()
plt.show()

# ==================== PRICING RECOMMENDATIONS ====================
print("\n" + "="*70)
print("PRICING RECOMMENDATIONS")
print("="*70)

for _, row in results_df.iterrows():
    elasticity = row['elasticity']
    sku_id = row['sku_id']
    category = row['category']
    
    print(f"\n SKU {sku_id} ({category}):")
    print(f"   Elasticity: {elasticity:.3f}")
    
    if elasticity < -1.5:
        print("  RECOMMENDATION: PRICE DECREASE")
        print("   Why? High elasticity - Price kam karne se revenue badhega")
    elif elasticity < -1:
        print("   RECOMMENDATION: CAREFUL PRICING")
        print("  Why? Moderate elasticity - Small price changes try karein")
    elif elasticity < -0.5:
        print("RECOMMENDATION: PRICE INCREASE")
        print("Why? Low elasticity - Price badhane se revenue badhega")
    else:
        print("RECOMMENDATION: STABLE PRICING")
        print(" Why? Very low elasticity - Demand price changes se kam affect hoti hai")

print("\n" + "="*70)
print("ANALYSIS COMPLETE! ")
print("="*70)
#Required liberary
import pandas as pd
import numpy as np
from datetime import datetime, timedelta #time delta isliya use ho rha hai kyuki humko date me kuch add karna hai

# Step 1: Pehle wala sales data load karo ya generate karo
# Agar pehle se nahi hai toh yeh code chalao
date_range = pd.date_range(start='2023-01-01', end='2023-12-31', freq='D')
skus = [
    {'sku_id':'123','category':'Election','base_price':50,'market_value':55},
    {'sku_id':'456','category':'Fashion','base_price':120,'market_value':130},
    {'sku_id':'789','category':'Grocery','base_price':20,'market_value':22},
]

# Step 2: Competitor data generate karo
competitor_data = []
competitors = ['Saving home','Kifaya','Chase value','imtiaz','Metro','Carrefour']

for sku in skus:
    sku_id = sku['sku_id']
    market_value = sku.get('market_value', sku.get('competitor_price'))
    base_price = sku['base_price']

    for date in date_range:
        for competitor in competitors:
            # Competitor ka price market value ke hisaab se generate karo
            # Competitor prices market value se 5-15% range mein honge
            comp_price_variation = np.random.uniform(0.85,1.15)
            comp_price = round(market_value * comp_price_variation, 2)

            # Competitor bhi promotions karta hai
            # Competitor bhi promotions karta hai
            comp_promotion = 0   # default: no promotion
            if np.random.rand() < 0.2:  # 20% chance of promotion
                comp_promotion = 1
                comp_price = round(comp_price * np.random.uniform(0.7,0.9), 2)  # 10-30% discount

            
            row = {
                'date': date.strftime('%Y-%m-%d'),
                'sku_id': sku_id,
                'competitor': competitor,
                'competitor_price': comp_price,
                'competitor_promotion': comp_promotion,
                'market_value': market_value,
                'our_base_price': base_price
            }
            competitor_data.append(row)

#Now we create the dataframe
comp_df = pd.DataFrame(competitor_data)
print(comp_df.head())
print(f"Total competitor price record {len(comp_df)}")

# CSV mein save karo
comp_df.to_csv('competitor_prices.csv', index=False)
print("Competitor data save to competitor_prices.csv")
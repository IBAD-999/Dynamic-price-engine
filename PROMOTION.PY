# Required libraries import karo
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Step 1: Pehle wala data load karo
# Maan lo humare paas dates aur SKUs already hain
date_range = pd.date_range(start='2023-01-01', end='2024-12-31', freq='D')
skus = ['123', '456', '789']
competitors = ['Amazon', 'Flipkart', 'Myntra', 'Nykaa', 'TataCLiQ']

# Step 2: Promotion types aur channels define karo
promotion_types = {
    'discount': ['10% OFF', '20% OFF', '30% OFF', '50% OFF', 'Buy 1 Get 1'],
    'festive': ['Diwali Sale', 'Christmas Sale', 'EOS Sale', 'Republic Day Sale'],
    'shipping': ['Free Shipping', 'Express Delivery', 'Cash on Delivery']
}

ad_channels = {
    'digital': ['Facebook Ads', 'Google Ads', 'Instagram Influencer', 'YouTube Ads'],
    'traditional': ['TV Commercial', 'Newspaper Ad', 'Radio Spot', 'Billboard'],
    'social': ['Twitter Campaign', 'LinkedIn Posts', 'WhatsApp Promotion']
}

# Step 3: Promotions data generate karo
promotions_data = []

for date in date_range:
    for sku_id in skus:
        # Hamari promotions (20% chance daily)
        if np.random.random() < 0.2:
            promo_type = np.random.choice(list(promotion_types.keys()))
            promo_name = np.random.choice(promotion_types[promo_type])
            ad_channel = np.random.choice(list(ad_channels.keys()))
            ad_name = np.random.choice(ad_channels[ad_channel])
            
            # Promotion intensity (1-10 scale)
            promo_intensity = np.random.randint(3, 9)
            
            # Social media metrics (virality)
            social_media_reach = np.random.randint(1000, 50000)
            engagement_rate = np.random.uniform(0.05, 0.15)  # 5-15%
            
            row = {
                'date': date.strftime('%Y-%m-%d'),
                'sku_id': sku_id,
                'our_promotion': 1,
                'our_promo_type': promo_type,
                'our_promo_name': promo_name,
                'our_ad_channel': ad_channel,
                'our_ad_name': ad_name,
                'our_promo_intensity': promo_intensity,
                'social_media_reach': social_media_reach,
                'engagement_rate': round(engagement_rate, 3),
                'is_holiday': 0
            }
            promotions_data.append(row)
        else:
            # No promotion
            row = {
                'date': date.strftime('%Y-%m-%d'),
                'sku_id': sku_id,
                'our_promotion': 0,
                'our_promo_type': 'None',
                'our_promo_name': 'None',
                'our_ad_channel': 'None',
                'our_ad_name': 'None',
                'our_promo_intensity': 0,
                'social_media_reach': 0,
                'engagement_rate': 0,
                'is_holiday': 0
            }
            promotions_data.append(row)

# Step 4: Competitor promotions add karo
for entry in promotions_data:
    date = entry['date']
    sku_id = entry['sku_id']
    
    # Competitor promotions (15% chance)
    comp_promotion = 0
    comp_promo_type = 'None'
    comp_promo_name = 'None'
    comp_discount = 0
    
    if np.random.random() < 0.15:
        comp_promotion = 1
        comp_promo_type = np.random.choice(list(promotion_types.keys()))
        comp_promo_name = np.random.choice(promotion_types[comp_promo_type])
        
        # Discount percentage estimate
        if 'OFF' in comp_promo_name:
            comp_discount = int(comp_promo_name.split('%')[0])
        elif 'Buy 1 Get 1' in comp_promo_name:
            comp_discount = 50
        else:
            comp_discount = np.random.randint(10, 40)
    
    entry['comp_promotion'] = comp_promotion
    entry['comp_promo_type'] = comp_promo_type
    entry['comp_promo_name'] = comp_promo_name
    entry['comp_discount'] = comp_discount

# Step 5: Holidays aur special events add karo
holiday_dates = [
    '2023-01-01', '2023-01-26', '2023-03-08', '2023-03-29', '2023-04-14',
    '2023-05-01', '2023-08-15', '2023-10-02', '2023-10-24', '2023-12-25',
    '2024-01-01', '2024-01-26', '2024-03-08', '2024-03-29', '2024-04-14',
    '2024-05-01', '2024-08-15', '2024-10-02', '2024-10-24', '2024-12-25'
]

for entry in promotions_data:
    if entry['date'] in holiday_dates:
        entry['is_holiday'] = 1
        # Holidays par promotion intensity badhao
        if entry['our_promotion'] == 1:
            entry['our_promo_intensity'] = min(10, entry['our_promo_intensity'] + 2)
            entry['social_media_reach'] = int(entry['social_media_reach'] * 1.5)

# Step 6: DataFrame banayo
promo_df = pd.DataFrame(promotions_data)
print(promo_df.head())
print(f"Total promotion records: {len(promo_df)}")

# CSV mein save karo
promo_df.to_csv('promotions.csv', index=False)
print("Promotions data saved to promotions.csv")
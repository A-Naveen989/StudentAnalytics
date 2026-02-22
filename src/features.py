def add_features(df):

    # engagement score
    df['engagement_score'] = (
        df['raisedhands'] +
        df['VisITedResources'] +
        df['AnnouncementsView'] +
        df['Discussion']
    )

    # activity level
    df['activity_level'] = df['engagement_score'] / 4

    # ⭐ create target ONLY if Class exists (training phase)
    if 'Class' in df.columns:
        df['risk'] = df['Class'].map({
            'L': 1,   # at risk
            'M': 0,
            'H': 0
        })
        df = df.drop(columns=['Class'])

    return df
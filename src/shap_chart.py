import matplotlib.pyplot as plt

def plot_shap_bar(impact, top_n=10):
    features = [f for f, _ in impact[:top_n]]
    values = [v for _, v in impact[:top_n]]

    plt.figure()
    plt.barh(features[::-1], values[::-1])
    plt.title("Top Factors Influencing Prediction")
    plt.xlabel("Impact on Risk")
    plt.tight_layout()
    plt.show()
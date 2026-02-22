import matplotlib.pyplot as plt

def show_dashboard(data_dict):
    labels = ["Hands Raised", "Resources Visited", "Announcements", "Discussion"]
    values = [
        data_dict["raisedhands"],
        data_dict["VisITedResources"],
        data_dict["AnnouncementsView"],
        data_dict["Discussion"]
    ]

    plt.figure()
    plt.bar(labels, values)
    plt.title("Student Engagement Dashboard")
    plt.ylabel("Activity Count")
    plt.tight_layout()
    plt.show()
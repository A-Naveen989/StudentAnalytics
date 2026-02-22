def generate_explanation(impact):
    positives = []
    negatives = []

    for feature, value in impact[:6]:
        name = feature.replace("_", " ")
        if value > 0:
            positives.append(name)
        else:
            negatives.append(name)

    text = "Student risk is influenced by "

    if positives:
        text += "higher " + ", ".join(positives)

    if negatives:
        text += " and lower " + ", ".join(negatives)

    return text + "."
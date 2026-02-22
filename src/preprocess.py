import pandas as pd

def load_data():
    # load dataset
    df = pd.read_csv("../data/xAPI-Edu-Data.csv")
    return df


def preprocess():
    df = load_data()

    # remove duplicates
    df = df.drop_duplicates()

    # convert gender to numeric
    df['gender'] = df['gender'].map({'M': 1, 'F': 0})

    # convert parent answer & satisfaction
    df['ParentAnsweringSurvey'] = df['ParentAnsweringSurvey'].map({'Yes': 1, 'No': 0})
    df['ParentschoolSatisfaction'] = df['ParentschoolSatisfaction'].map({'Good': 1, 'Bad': 0})
    df['StudentAbsenceDays'] = df['StudentAbsenceDays'].map({'Under-7': 0, 'Above-7': 1})

    # one-hot encode categorical columns
    cat_cols = [
        'NationalITy', 'PlaceofBirth', 'StageID',
        'GradeID', 'SectionID', 'Topic', 'Semester',
        'Relation'
    ]

    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    return df
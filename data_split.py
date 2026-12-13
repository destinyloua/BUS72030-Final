import pandas as pd
from sklearn.model_selection import train_test_split
# cd BUS72030-Final -- if running this file specifically for testing 

def get_data():
    # Load clean data 
    df = pd.read_csv("pollution_cleaned.csv")

    features = [
    'pollution',
    'dew',
    'temp',
    'press',
    'wnd_spd',
    'snow',
    'rain',
    'wnd_dir_NE',
    'wnd_dir_NW',
    'wnd_dir_SE',
    'wnd_dir_cv'
    ]

    # Using 80/20 split for training and testing 
    train, test = train_test_split(
        df,
        test_size=0.2,
        shuffle=False       # Maintaining chronological order 
    )

    # Separating variables 
    # X is the weather conditions 
    # y is the pollution target 

    X_train = train[features]
    y_train = train['pollution_target']

    X_test = test[features]
    y_test = test['pollution_target']

    # Checking dataset dimensions
    print("Training features:", X_train.shape)
    print("Testing features:", X_test.shape)
    print("Training target:", y_train.shape)
    print("Testing target:", y_test.shape)
    
    return X_train, X_test, y_train, y_test, features

# Testing split 
if __name__ == "__main__":
    get_data()
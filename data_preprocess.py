import pandas as pd

def load_data():
    
    data = {
        "text": [
            "I love this product",
            "This is amazing",
            "I hate this",
            "Very bad experience",
            "It is okay"
        ],
        "label": [1, 1, 0, 0, 1]
    }
    
    df = pd.DataFrame(data)
    
    return df


if __name__ == "__main__":
    
    df = load_data()
    print(df)
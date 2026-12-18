from app.ml.urlbert_predictor import predict_url

if __name__ == "__main__":
    # Reserved example domain; no network request is made to this URL.
    print(predict_url("https://example.com/account/login"))

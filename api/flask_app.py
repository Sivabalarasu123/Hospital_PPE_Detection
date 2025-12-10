from flask import Flask, request, jsonify
import tempfile, os
from src.predict import Predictor

app = Flask(__name__)
predictor = Predictor()

@app.route('/health', methods=["GET"])
def health():
    return jsonify({'status':'OK'})

@app.route('/predict', methods=["POST"])
def predict():
    if 'file' not in request.files:
        return jsonify({'error':'file not provided'}), 400
    f = request.files['file']
    temp = tempfile.NamedTemporaryFile(delete=False, suffix='.jpg')
    temp_path = temp.name
    temp.close()
    f.save(temp_path)
    try:
        result = predictor.predict(temp.name)
        return jsonify({
            "predicted_class": result["Predicted"],
            "confidence": result["Confidence"]
        }), 200
    finally:
        try:
            os.unlink(temp.name)
        except:
            pass

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000, debug=True)
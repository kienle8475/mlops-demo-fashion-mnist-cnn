# -*- coding: utf-8 -*-
"""
Flask application for Fashion MNIST CNN model inference
Loads model from Databricks UC (MLflow Model Registry)
"""

import os
import io
import base64
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
import numpy as np
from PIL import Image
import mlflow
import mlflow.tensorflow
from mlflow.tracking import MlflowClient

# Load environment variables from .env file
load_dotenv()

# Validate required environment variables
required_vars = ["DATABRICKS_TOKEN", "DATABRICKS_HOST"]
missing_vars = [var for var in required_vars if not os.getenv(var)]
if missing_vars:
    raise ValueError(
        f"Missing required environment variables: {', '.join(missing_vars)}. "
        f"Please create a .env file based on .env.example"
    )

# Configure Databricks connection from environment variables
os.environ["DATABRICKS_TOKEN"] = os.getenv("DATABRICKS_TOKEN")
os.environ["DATABRICKS_HOST"] = os.getenv("DATABRICKS_HOST")
os.environ["MLFLOW_TRACKING_URI"] = os.getenv("MLFLOW_TRACKING_URI", "databricks")
os.environ["MLFLOW_REGISTRY_URI"] = os.getenv("MLFLOW_REGISTRY_URI", "databricks-uc")

# Initialize Flask app
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'

# Create upload folder if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Model configuration from environment variables
MODEL_NAME = os.getenv("MODEL_NAME", "workspace.default.fashion_mnist_cnn")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "production")

# Fashion MNIST class names
CLASS_NAMES = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

# Global variable to cache loaded model and model info
model = None
model_info = None


def get_model_info():
    """
    Get detailed information about the registered model from Databricks UC
    Returns information including run name, model id, version, metrics, etc.
    """
    global model_info
    
    if model_info is None:
        try:
            mlflow.set_tracking_uri("databricks")
            client = MlflowClient()
            
            # Get model version from alias
            model_version = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
            
            # Get run details
            run_id = model_version.run_id
            run = client.get_run(run_id)
            
            # Extract model information
            model_info = {
                'model_name': MODEL_NAME,
                'model_alias': MODEL_ALIAS,
                'model_version': model_version.version,
                'model_id': model_version.name,  # Full model name
                'run_id': run_id,
                'run_name': run.info.run_name if run.info.run_name else f"Run {run_id[:8]}",
                'experiment_id': run.info.experiment_id,
                'status': model_version.status,
                'creation_timestamp': model_version.creation_timestamp,
                'last_updated_timestamp': model_version.last_updated_timestamp,
                'user_id': model_version.user_id,
                'description': model_version.description if hasattr(model_version, 'description') else None,
                'metrics': dict(run.data.metrics) if run.data.metrics else {},
                'params': dict(run.data.params) if run.data.params else {},
                'tags': dict(run.data.tags) if run.data.tags else {},
                'model_uri': f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
            }
            
            print(f"Model info loaded:")
            print(f"  - Model Name: {model_info['model_name']}")
            print(f"  - Model Version: {model_info['model_version']}")
            print(f"  - Run ID: {model_info['run_id']}")
            print(f"  - Run Name: {model_info['run_name']}")
            print(f"  - Model URI: {model_info['model_uri']}")
            
        except Exception as e:
            print(f"Error getting model info: {str(e)}")
            # Return basic info if detailed info fails
            model_info = {
                'model_name': MODEL_NAME,
                'model_alias': MODEL_ALIAS,
                'error': str(e)
            }
    
    return model_info


def load_model():
    """
    Load the production model from Databricks UC
    Uses MLflow to load the model registered in the model registry
    Also loads model information
    """
    global model
    
    if model is None:
        try:
            print(f"Loading model '{MODEL_NAME}' with alias '{MODEL_ALIAS}'...")
            mlflow.set_tracking_uri("databricks")
            
            # Load model from registry using alias
            model_uri = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
            model = mlflow.tensorflow.load_model(model_uri)
            print(f"Model loaded successfully from {model_uri}")
            
            # Load model information
            get_model_info()
            
        except Exception as e:
            print(f"Error loading model: {str(e)}")
            raise
    
    return model


def preprocess_image(image_file):
    """
    Preprocess uploaded image to match model input requirements
    - Resize to 28x28 pixels
    - Convert to grayscale
    - Normalize pixel values to [0, 1]
    - Add channel dimension for CNN input shape (28, 28, 1)
    
    Args:
        image_file: File object from Flask request
        
    Returns:
        Preprocessed image array with shape (1, 28, 28, 1)
    """
    try:
        # Open image
        image = Image.open(io.BytesIO(image_file.read()))
        
        # Convert to grayscale if needed
        if image.mode != 'L':
            image = image.convert('L')
        
        # Resize to 28x28 (Fashion MNIST input size)
        image = image.resize((28, 28), Image.Resampling.LANCZOS)
        
        # Convert to numpy array
        img_array = np.array(image, dtype=np.float32)
        
        # Normalize to [0, 1] range (Fashion MNIST uses 0-255 pixel values)
        img_array = img_array / 255.0
        
        # Add batch dimension and channel dimension: (28, 28) -> (1, 28, 28, 1)
        img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
        img_array = np.expand_dims(img_array, axis=-1)  # Add channel dimension
        
        return img_array
    
    except Exception as e:
        raise ValueError(f"Error preprocessing image: {str(e)}")


def predict_image(image_array):
    """
    Make prediction using the loaded model
    
    Args:
        image_array: Preprocessed image array with shape (1, 28, 28, 1)
        
    Returns:
        Dictionary containing prediction results
    """
    try:
        # Load model if not already loaded
        model = load_model()
        
        # Make prediction
        predictions = model.predict(image_array, verbose=0)
        
        # Get predicted class and confidence
        predicted_class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class_idx])
        
        # Get top 3 predictions
        top3_indices = np.argsort(predictions[0])[-3:][::-1]
        top3_predictions = [
            {
                'class': CLASS_NAMES[idx],
                'confidence': float(predictions[0][idx])
            }
            for idx in top3_indices
        ]
        
        return {
            'predicted_class': CLASS_NAMES[predicted_class_idx],
            'confidence': confidence,
            'all_predictions': {
                CLASS_NAMES[i]: float(predictions[0][i])
                for i in range(len(CLASS_NAMES))
            },
            'top3': top3_predictions
        }
    
    except Exception as e:
        raise ValueError(f"Error making prediction: {str(e)}")


@app.route('/')
def index():
    """Render the main page with upload form"""
    # Get model info to display on page
    model_info_data = None
    try:
        if model_info is None:
            get_model_info()
        model_info_data = model_info
    except Exception as e:
        print(f"Could not load model info: {str(e)}")
    
    return render_template('index.html', class_names=CLASS_NAMES, model_info=model_info_data)


@app.route('/predict', methods=['POST'])
def predict():
    """
    Handle image upload and prediction
    Accepts POST request with image file
    Returns JSON response with prediction results
    """
    try:
        # Check if file is present
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400
        
        file = request.files['image']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Preprocess image
        image_array = preprocess_image(file)
        
        # Make prediction
        result = predict_image(image_array)
        
        # Convert image array to base64 for display
        img_for_display = (image_array[0, :, :, 0] * 255).astype(np.uint8)
        img_pil = Image.fromarray(img_for_display, mode='L')
        
        buffer = io.BytesIO()
        img_pil.save(buffer, format='PNG')
        img_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
        
        result['image_base64'] = img_base64
        
        return jsonify(result)
    
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        return jsonify({'error': f'Server error: {str(e)}'}), 500


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    try:
        model = load_model()
        info = get_model_info()
        return jsonify({
            'status': 'healthy',
            'model_name': MODEL_NAME,
            'model_alias': MODEL_ALIAS,
            'model_loaded': model is not None,
            'model_info': info
        })
    except Exception as e:
        return jsonify({
            'status': 'unhealthy',
            'error': str(e)
        }), 500


@app.route('/model-info', methods=['GET'])
def model_info_endpoint():
    """
    Get detailed model information endpoint
    Returns comprehensive information about the loaded model
    """
    try:
        # Ensure model is loaded
        load_model()
        info = get_model_info()
        return jsonify(info)
    except Exception as e:
        return jsonify({
            'error': str(e)
        }), 500


@app.route('/reload-model', methods=['POST'])
def reload_model():
    """
    Reload model from Databricks UC
    Useful when new model version is deployed
    Clears cached model and reloads from registry
    """
    global model, model_info
    
    try:
        print("Reloading model from Databricks UC...")
        
        # Reset cache
        model = None
        model_info = None
        
        # Reload model
        load_model()
        info = get_model_info()
        
        print(f"Model reloaded successfully! Version: {info.get('model_version')}")
        
        return jsonify({
            'status': 'success',
            'message': 'Model reloaded successfully',
            'model_info': info
        })
    except Exception as e:
        print(f"Error reloading model: {str(e)}")
        return jsonify({
            'status': 'error',
            'error': str(e)
        }), 500


if __name__ == '__main__':
    # Load model at startup
    print("Initializing Flask app...")
    try:
        load_model()
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Warning: Could not load model at startup: {str(e)}")
        print("Model will be loaded on first prediction request.")
    
    # Run Flask app
    app.run(debug=True, host='0.0.0.0', port=5000)


"""
FastAPI Endpoints for Fraud Detection System
Provides API for detecting AI-generated artwork uploads
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
import uvicorn
import os
from PIL import Image
import io
import torch

from fraud_detection_inference import FraudDetector


# Pydantic models for API responses
class FraudDetectionResponse(BaseModel):
    """Model for fraud detection API response"""
    prediction: str = Field(..., description="Prediction: 'real_artwork' or 'ai_generated'")
    confidence: float = Field(..., description="Confidence score (0-1)")
    probabilities: dict = Field(..., description="Probabilities for each class")
    is_fraudulent: bool = Field(..., description="Whether the artwork is flagged as fraudulent")
    threshold: float = Field(..., description="Threshold used for classification")
    message: str = Field(..., description="Human-readable message")


class FraudDetectionStatus(BaseModel):
    """Model for fraud detector status response"""
    status: str = Field(..., description="Service status")
    model_loaded: bool = Field(..., description="Whether model is loaded")
    model_path: str = Field(..., description="Path to the loaded model")
    threshold: float = Field(..., description="Current classification threshold")
    device: str = Field(..., description="Device being used (CPU/CUDA)")


# Initialize FastAPI app
app = FastAPI(
    title="Artwork Fraud Detection API",
    description="AI-powered detection of fake/AI-generated artwork uploads",
    version="1.0.0",
    docs_url="/fraud-detection/docs",
    redoc_url="/fraud-detection/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global fraud detector instance
fraud_detector: Optional[FraudDetector] = None
MODEL_PATH = "models/fraud_detector_resnet50_best.pth"
DEFAULT_THRESHOLD = 0.6  # Higher threshold for fraud detection (fewer false positives)


@app.on_event("startup")
async def startup_event():
    """Initialize fraud detector on startup"""
    global fraud_detector
    
    print("Starting Artwork Fraud Detection API...")
    
    if os.path.exists(MODEL_PATH):
        print(f"Loading fraud detection model from {MODEL_PATH}...")
        try:
            fraud_detector = FraudDetector(
                model_path=MODEL_PATH,
                threshold=DEFAULT_THRESHOLD
            )
            print("✅ Fraud detection model loaded successfully!")
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            print("⚠️  Fraud detection will not be available")
    else:
        print(f"⚠️  Model not found: {MODEL_PATH}")
        print("⚠️  Please train the model first using train_fraud_detector.py")
        print("⚠️  Fraud detection will not be available")


@app.get("/", response_model=FraudDetectionStatus)
async def root():
    """Root endpoint - service status"""
    if fraud_detector is None:
        return FraudDetectionStatus(
            status="model_not_loaded",
            model_loaded=False,
            model_path=MODEL_PATH,
            threshold=DEFAULT_THRESHOLD,
            device="N/A"
        )
    
    return FraudDetectionStatus(
        status="operational",
        model_loaded=True,
        model_path=MODEL_PATH,
        threshold=fraud_detector.threshold,
        device=str(fraud_detector.device)
    )


@app.get("/status", response_model=FraudDetectionStatus)
async def get_status():
    """Get fraud detector status"""
    return await root()


@app.post("/detect-fraud", response_model=FraudDetectionResponse)
async def detect_fraud(
    file: UploadFile = File(..., description="Artwork image file to analyze"),
    threshold: Optional[float] = Form(None, description="Optional custom threshold (0.0-1.0)")
):
    """
    Detect whether an uploaded artwork image is AI-generated
    
    Args:
        file: Uploaded image file (JPG, PNG, etc.)
        threshold: Optional custom threshold for classification
        
    Returns:
        Fraud detection results with prediction and confidence scores
    """
    if fraud_detector is None:
        raise HTTPException(
            status_code=503,
            detail="Fraud detection model not loaded. Please ensure the model is trained and available."
        )
    
    # Validate file type
    if not file.content_type.startswith('image/'):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type: {file.content_type}. Please upload an image file."
        )
    
    try:
        # Read image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert('RGB')
        
        # Set custom threshold if provided
        if threshold is not None:
            if not 0.0 <= threshold <= 1.0:
                raise HTTPException(
                    status_code=400,
                    detail="Threshold must be between 0.0 and 1.0"
                )
            original_threshold = fraud_detector.threshold
            fraud_detector.set_threshold(threshold)
        
        # Make prediction
        result = fraud_detector.predict(image)
        
        # Restore original threshold if it was changed
        if threshold is not None:
            fraud_detector.set_threshold(original_threshold)
        
        # Create response message
        if result['is_fraudulent']:
            message = f"⚠️ WARNING: This artwork appears to be AI-generated (Confidence: {result['confidence']:.1%}). Upload flagged for review."
        else:
            message = f"✅ This artwork appears to be genuine handmade art (Confidence: {result['confidence']:.1%})."
        
        return FraudDetectionResponse(
            prediction=result['prediction'],
            confidence=result['confidence'],
            probabilities=result['probabilities'],
            is_fraudulent=result['is_fraudulent'],
            threshold=result['threshold'],
            message=message
        )
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing image: {str(e)}"
        )


@app.post("/detect-fraud-url")
async def detect_fraud_from_url(
    image_url: str = Form(..., description="URL of the artwork image"),
    threshold: Optional[float] = Form(None, description="Optional custom threshold")
):
    """
    Detect fraud from an image URL
    
    Args:
        image_url: URL of the image to analyze
        threshold: Optional custom threshold
        
    Returns:
        Fraud detection results
    """
    if fraud_detector is None:
        raise HTTPException(
            status_code=503,
            detail="Fraud detection model not loaded"
        )
    
    try:
        import requests
        
        # Download image
        response = requests.get(image_url, timeout=10)
        response.raise_for_status()
        
        # Open image
        image = Image.open(io.BytesIO(response.content)).convert('RGB')
        
        # Set custom threshold if provided
        if threshold is not None:
            if not 0.0 <= threshold <= 1.0:
                raise HTTPException(
                    status_code=400,
                    detail="Threshold must be between 0.0 and 1.0"
                )
            original_threshold = fraud_detector.threshold
            fraud_detector.set_threshold(threshold)
        
        # Make prediction
        result = fraud_detector.predict(image)
        
        # Restore threshold
        if threshold is not None:
            fraud_detector.set_threshold(original_threshold)
        
        # Create message
        if result['is_fraudulent']:
            message = f"⚠️ WARNING: This artwork appears to be AI-generated (Confidence: {result['confidence']:.1%})."
        else:
            message = f"✅ This artwork appears to be genuine (Confidence: {result['confidence']:.1%})."
        
        return FraudDetectionResponse(
            prediction=result['prediction'],
            confidence=result['confidence'],
            probabilities=result['probabilities'],
            is_fraudulent=result['is_fraudulent'],
            threshold=result['threshold'],
            message=message
        )
    
    except requests.exceptions.RequestException as e:
        raise HTTPException(
            status_code=400,
            detail=f"Error downloading image from URL: {str(e)}"
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing image: {str(e)}"
        )


@app.put("/threshold/{new_threshold}")
async def update_threshold(new_threshold: float):
    """
    Update the fraud detection threshold
    
    Args:
        new_threshold: New threshold value (0.0 to 1.0)
        
    Returns:
        Updated threshold information
    """
    if fraud_detector is None:
        raise HTTPException(
            status_code=503,
            detail="Fraud detection model not loaded"
        )
    
    if not 0.0 <= new_threshold <= 1.0:
        raise HTTPException(
            status_code=400,
            detail="Threshold must be between 0.0 and 1.0"
        )
    
    fraud_detector.set_threshold(new_threshold)
    
    return {
        "message": f"Threshold updated successfully",
        "new_threshold": new_threshold,
        "note": "Higher threshold = fewer false positives (more conservative), Lower threshold = catches more frauds but may have false positives"
    }


if __name__ == "__main__":
    # Run the API server
    uvicorn.run(
        "fraud_detection_api:app",
        host="0.0.0.0",
        port=8001,
        reload=True,
        log_level="info"
    )

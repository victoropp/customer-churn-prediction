# Deployment Guide - Customer Churn Prediction

This guide covers multiple deployment options for the Customer Churn Prediction project.

## 📋 Prerequisites

- Python 3.8 or higher
- Git (for version control)
- GitHub account (for Streamlit Cloud deployment)
- Docker (optional, for containerized deployment)

## 🚀 Deployment Options

### Option 1: Streamlit Cloud (Recommended)

**Easiest and fastest deployment option - completely free!**

#### Steps:

1. **Push to GitHub**
   ```bash
   cd customer_churn
   git init
   git add .
   git commit -m "Initial commit: Customer Churn Prediction"
   git branch -M main
   git remote add origin https://github.com/YOUR_USERNAME/customer-churn-prediction.git
   git push -u origin main
   ```

2. **Deploy to Streamlit Cloud**
   - Go to [share.streamlit.io](https://share.streamlit.io)
   - Sign in with GitHub
   - Click "New app"
   - Select your repository: `customer-churn-prediction`
   - Set main file path: `Home.py`
   - Click "Deploy"

3. **Done!**
   - Your app will be live at: `https://YOUR_USERNAME-customer-churn-prediction.streamlit.app`
   - Automatic updates on every git push

#### Configuration

Create `.streamlit/config.toml` (optional):
```toml
[theme]
primaryColor = "#1f77b4"
backgroundColor = "#ffffff"
secondaryBackgroundColor = "#f0f2f6"
textColor = "#262730"
font = "sans serif"

[server]
headless = true
port = 8501
```

---

### Option 2: Local Development

**For testing and development**

#### Steps:

1. **Clone Repository**
   ```bash
   git clone https://github.com/YOUR_USERNAME/customer-churn-prediction.git
   cd customer-churn-prediction
   ```

2. **Create Virtual Environment**
   ```bash
   python -m venv .venv
   
   # Windows
   .venv\Scripts\activate
   
   # Linux/Mac
   source .venv/bin/activate
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run Streamlit App**
   ```bash
   streamlit run Home.py
   ```

5. **Access App**
   - Open browser to: `http://localhost:8501`

---

### Option 3: Docker Deployment

**For containerized deployment**

#### Create Dockerfile

```dockerfile
FROM python:3.9-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Expose port
EXPOSE 8501

# Health check
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health

# Run Streamlit
ENTRYPOINT ["streamlit", "run", "Home.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

#### Build and Run

```bash
# Build image
docker build -t customer-churn-prediction .

# Run container
docker run -p 8501:8501 customer-churn-prediction

# Access at http://localhost:8501
```

#### Docker Compose (Optional)

Create `docker-compose.yml`:
```yaml
version: '3.8'

services:
  streamlit:
    build: .
    ports:
      - "8501:8501"
    volumes:
      - ./data:/app/data
      - ./models:/app/models
    environment:
      - STREAMLIT_SERVER_PORT=8501
      - STREAMLIT_SERVER_ADDRESS=0.0.0.0
```

Run with:
```bash
docker-compose up
```

---

### Option 4: FastAPI Deployment

**For REST API deployment**

#### Create API (deployment/api.py)

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from modeling import load_model
import config

app = FastAPI(title="Customer Churn Prediction API")

# Load model at startup
model = load_model(config.BEST_MODEL_FILE)

class CustomerData(BaseModel):
    Tenure: float
    CityTier: int
    WarehouseToHome: float
    PreferredLoginDevice: str
    PreferredPaymentMode: str
    Gender: str
    HourSpendOnApp: float
    NumberOfDeviceRegistered: int
    PreferedOrderCat: str
    SatisfactionScore: int
    MaritalStatus: str
    NumberOfAddress: int
    Complain: int
    OrderAmountHikeFromlastYear: float
    CouponUsed: float
    OrderCount: float
    DaySinceLastOrder: float
    CashbackAmount: float

@app.get("/")
def root():
    return {"message": "Customer Churn Prediction API", "status": "running"}

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict")
def predict(customer: CustomerData):
    try:
        # Convert to DataFrame
        df = pd.DataFrame([customer.dict()])
        
        # Make prediction
        churn_proba = model.predict_proba(df)[0, 1]
        churn_pred = int(churn_proba >= 0.14)  # Optimal threshold
        
        return {
            "churn_probability": float(churn_proba),
            "churn_prediction": churn_pred,
            "risk_level": "High" if churn_proba >= 0.7 else "Medium" if churn_proba >= 0.3 else "Low"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
```

#### Run FastAPI

```bash
# Install FastAPI
pip install fastapi uvicorn

# Run server
uvicorn deployment.api:app --host 0.0.0.0 --port 8000 --reload

# Access API docs at http://localhost:8000/docs
```

---

### Option 5: Heroku Deployment

**For cloud deployment with Heroku**

#### Setup Files

Create `Procfile`:
```
web: streamlit run Home.py --server.port=$PORT --server.address=0.0.0.0
```

Create `setup.sh`:
```bash
mkdir -p ~/.streamlit/

echo "\
[server]\n\
headless = true\n\
port = $PORT\n\
enableCORS = false\n\
\n\
" > ~/.streamlit/config.toml
```

#### Deploy to Heroku

```bash
# Login to Heroku
heroku login

# Create app
heroku create customer-churn-prediction

# Push to Heroku
git push heroku main

# Open app
heroku open
```

---

## 🔒 Security Considerations

### Environment Variables

For production, use environment variables for sensitive data:

Create `.env` file (add to .gitignore):
```
MODEL_PATH=/path/to/models
DATA_PATH=/path/to/data
API_KEY=your_api_key
```

Load in Python:
```python
import os
from dotenv import load_dotenv

load_dotenv()
model_path = os.getenv('MODEL_PATH')
```

### API Security

For FastAPI deployment, add authentication:

```python
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

security = HTTPBearer()

@app.post("/predict")
def predict(customer: CustomerData, credentials: HTTPAuthorizationCredentials = Depends(security)):
    # Verify token
    if credentials.credentials != os.getenv('API_KEY'):
        raise HTTPException(status_code=401, detail="Invalid token")
    # ... rest of code
```

---

## 📊 Monitoring & Logging

### Add Logging

```python
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('app.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

# Use in code
logger.info("Prediction made for customer")
logger.error(f"Error: {str(e)}")
```

### Performance Monitoring

Track prediction latency and model performance:

```python
import time

start_time = time.time()
prediction = model.predict(data)
latency = time.time() - start_time

logger.info(f"Prediction latency: {latency:.3f}s")
```

---

## 🔄 CI/CD Pipeline

### GitHub Actions

Create `.github/workflows/deploy.yml`:

```yaml
name: Deploy to Streamlit Cloud

on:
  push:
    branches: [ main ]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v2
    - name: Set up Python
      uses: actions/setup-python@v2
      with:
        python-version: 3.9
    - name: Install dependencies
      run: |
        pip install -r requirements.txt
    - name: Run tests
      run: |
        pytest tests/
```

---

## 📝 Deployment Checklist

Before deploying to production:

- [ ] Test all Streamlit pages locally
- [ ] Verify model predictions are accurate
- [ ] Check all dependencies in requirements.txt
- [ ] Add .gitignore for sensitive files
- [ ] Update README with deployment URL
- [ ] Test on different browsers
- [ ] Set up error logging
- [ ] Configure environment variables
- [ ] Add API rate limiting (if using FastAPI)
- [ ] Set up monitoring/analytics
- [ ] Create backup of models
- [ ] Document API endpoints
- [ ] Test with sample data
- [ ] Verify mobile responsiveness

---

## 🆘 Troubleshooting

### Common Issues

**Issue**: ModuleNotFoundError
```bash
# Solution: Ensure all dependencies are in requirements.txt
pip freeze > requirements.txt
```

**Issue**: Model file not found
```bash
# Solution: Ensure models are in the correct directory
python -m src.train  # Retrain models
```

**Issue**: Streamlit port already in use
```bash
# Solution: Use different port
streamlit run Home.py --server.port=8502
```

**Issue**: Out of memory on Streamlit Cloud
```bash
# Solution: Optimize model size or use model compression
# Consider using pickle protocol 4 for smaller files
```

---

## 📞 Support

For issues or questions:
- Check the README.md
- Review error logs
- Contact: Victor Collins Oppon

---

**Happy Deploying! 🚀**

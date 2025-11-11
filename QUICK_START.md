# 🚀 Quick Start Guide - Air Pollution Analytics Website

## Step-by-Step Instructions

### **Step 1: Start the Backend API** 

Open a **PowerShell** or **Terminal** window:

```powershell
# Make sure you're in the project root directory
cd C:\Users\dabaa\OneDrive\Desktop\BDA_2

# Activate your virtual environment (if using one)
# bigdata2_env\Scripts\activate  # Uncomment if needed

# Navigate to backend folder
cd backend

# Install dependencies (if not already done)
pip install -r requirements.txt

# Start the backend server
python main.py
```

**Expected Output:**
```
INFO:     Started server process
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000
```

✅ **Backend is running!** Keep this window open.

---

### **Step 2: Start the Frontend Website**

Open a **NEW** PowerShell or Terminal window:

```powershell
# Navigate to project root
cd C:\Users\dabaa\OneDrive\Desktop\BDA_2

# Navigate to frontend folder
cd air_website

# Install dependencies (first time only)
npm install

# Start the development server
npm run dev
```

**Expected Output:**
```
  VITE v6.3.5  ready in 500 ms

  ➜  Local:   http://localhost:5173/
  ➜  Network: use --host to expose
```

✅ **Frontend is running!**

---

### **Step 3: Open the Website**

Open your browser and go to:
- **Website**: http://localhost:5173
- **API Docs**: http://localhost:8000/docs (optional - to see API endpoints)

---

## 📋 What You Should See

1. **Landing Page** - Overview of the air quality analytics
2. **Dashboard** - Real-time charts and KPIs
3. **Predictions** - ML-powered AQI forecasts
4. **Sources Menu** - Construction, Vehicle, Industrial analysis
5. **Compare** - Dataset comparison tools

---

## ⚠️ Troubleshooting

### **Backend Issues:**

**Error: "ModuleNotFoundError: No module named 'fastapi'"**
```powershell
# Solution: Install dependencies
cd backend
pip install -r requirements.txt
```

**Error: "Port 8000 already in use"**
```powershell
# Solution: Change port in backend/main.py
# Or kill the process using port 8000
```

**Error: "File not found" (CSV/JSON files)**
- Make sure all data files are in the correct locations:
  - `air_quality_data/air_quality_records_delhi_ncr.csv`
  - `final_data_cleaned.csv`
  - `dataset_normal/construction.csv`
  - `dataset_normal/vehicle.csv`
  - `dataset_normal/industrial.csv`

### **Frontend Issues:**

**Error: "Cannot connect to API"**
- Make sure backend is running on port 8000
- Check browser console for errors
- Verify `VITE_API_URL` in `air_website/.env` (if exists)

**Error: "npm install fails"**
```powershell
# Solution: Clear cache and reinstall
cd air_website
rm -rf node_modules package-lock.json
npm install
```

---

## 🎯 Quick Commands Reference

### Backend
```powershell
cd backend
python main.py                    # Start server
python -m uvicorn main:app --reload  # Alternative start
```

### Frontend
```powershell
cd air_website
npm install      # Install dependencies (first time)
npm run dev      # Start development server
npm run build    # Build for production
```

---

## ✅ Checklist

Before running:
- [ ] Python 3.8+ installed
- [ ] Node.js 18+ installed
- [ ] All data files in correct locations
- [ ] Backend dependencies installed (`pip install -r backend/requirements.txt`)
- [ ] Frontend dependencies installed (`npm install` in `air_website/`)

When running:
- [ ] Backend server running on http://localhost:8000
- [ ] Frontend server running on http://localhost:5173
- [ ] No errors in backend terminal
- [ ] No errors in frontend terminal
- [ ] Website loads in browser

---

## 📞 Need Help?

1. Check `SETUP_INSTRUCTIONS.md` for detailed setup
2. Check `IMPLEMENTATION_SUMMARY.md` for feature overview
3. Check backend logs for API errors
4. Check browser console (F12) for frontend errors

---

## 🎉 You're Ready!

Once both servers are running, you can:
- View real-time air quality data
- Analyze construction, vehicle, and industrial pollution
- Get ML-powered predictions
- Compare datasets
- Explore interactive visualizations

**Enjoy exploring your air quality analytics!** 🌬️


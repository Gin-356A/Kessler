# Kessler 🛰️

**AI-powered space traffic monitoring and collision-warning system.**

Built for a 48-hour hackathon.

## Features (Step 1)

- Fetches real satellite data from CelesTrak GP API (OMM CSV format)
- Tracks ISS, Starlink satellites, and Cosmos 2251 debris
- Validates orbital data with Pydantic models
- Verifies Skyfield OMM parsing compatibility
- In-memory caching with configurable refresh intervals
- FastAPI REST endpoints with Swagger docs

## Quick Start (Windows PowerShell)

```powershell
# 1. Navigate to the backend directory
cd Kessler\backend

# 2. Create a virtual environment
python -m venv venv

# 3. Activate it
.\venv\Scripts\Activate.ps1

# 4. Install dependencies
pip install -r requirements.txt

# 5. Copy the example env file
Copy-Item .env.example .env

# 6. Start the server
uvicorn app.main:app --reload

# 7. Open the API docs
# Navigate to http://127.0.0.1:8000/docs
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | Health check |
| GET | `/api/satellites` | List satellites (optional: `?category=iss&limit=10`) |
| GET | `/api/satellites/summary` | Dataset summary |
| GET | `/api/satellites/{norad_id}` | Satellite by NORAD ID |

## Running Tests

```powershell
# From the backend directory with venv activated
pytest tests/ -v
```

## Project Structure

```
Kessler/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py          # FastAPI app & endpoints
│   │   ├── config.py        # Configuration via env vars
│   │   ├── models/
│   │   │   ├── __init__.py
│   │   │   └── satellite.py # Pydantic data models
│   │   ├── routers/
│   │   │   ├── __init__.py
│   │   │   └── satellite_router.py  # API route handlers
│   │   └── services/
│   │       ├── __init__.py
│   │       └── satellite_service.py # Data fetching & caching
│   ├── tests/
│   │   └── test_satellites.py       # Pytest suite
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   └── .gitkeep
├── .gitignore
└── README.md
```

## Data Sources

- [CelesTrak GP API](https://celestrak.org/NORAD/elements/gp.php)
- Format: OMM-compatible CSV

## Tech Stack

- Python, FastAPI, Uvicorn
- Skyfield (orbital mechanics)
- HTTPX (async HTTP client)
- Pydantic (data validation)
- Pytest (testing)

## License

Hackathon project — not for production use.

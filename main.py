from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
import os
import uuid
from pathlib import Path
import shutil
from image_processor import PhotoProcessor

app = FastAPI(title="Photo Processing API", version="1.0.0")

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/processed", StaticFiles(directory="processed"), name="processed")

# Initialize photo processor
processor = PhotoProcessor()

# Create directories if they don't exist
os.makedirs("uploads", exist_ok=True)
os.makedirs("processed", exist_ok=True)
os.makedirs("static", exist_ok=True)

@app.get("/", response_class=HTMLResponse)
async def home():
    return """
    <html>
        <head>
            <title>Photo Processor</title>
            <style>
                body { font-family: Arial, sans-serif; max-width: 800px; margin: 0 auto; padding: 20px; }
                .upload-area { border: 2px dashed #ccc; padding: 20px; text-align: center; margin: 20px 0; }
                .result { margin: 20px 0; }
                img { max-width: 100%; height: auto; margin: 10px; }
            </style>
        </head>
        <body>
            <h1>Photo Processing API</h1>
            <div class="upload-area">
                <form action="/process-photo/" enctype="multipart/form-data" method="post">
                    <input name="file" type="file" accept="image/*" required>
                    <br><br>
                    <button type="submit">Process Photo</button>
                </form>
            </div>
            <div class="result" id="result"></div>
        </body>
    </html>
    """

@app.post("/process-photo/")
async def process_photo(file: UploadFile = File(...)):
    # Validate file type
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    # Generate unique filename
    file_id = str(uuid.uuid4())
    file_extension = Path(file.filename).suffix.lower()
    if not file_extension:
        file_extension = '.jpg'
    
    input_path = f"uploads/{file_id}_input{file_extension}"
    output_path = f"processed/{file_id}_processed.jpg"
    
    try:
        # Save uploaded file
        with open(input_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Process the image
        success = await processor.process_image(input_path, output_path)
        
        if not success:
            raise HTTPException(status_code=500, detail="Failed to process image")
        
        # Clean up input file
        os.remove(input_path)
        
        return {
            "message": "Photo processed successfully",
            "processed_image_url": f"/processed/{file_id}_processed.jpg",
            "file_id": file_id
        }
    
    except Exception as e:
        # Clean up files in case of error
        if os.path.exists(input_path):
            os.remove(input_path)
        if os.path.exists(output_path):
            os.remove(output_path)
        
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")

@app.get("/health")
async def health_check():
    return {"status": "healthy", "message": "Photo processing API is running"}

if __name__ == "__main__":
    import uvicorn
    print("Starting server...")
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=True)
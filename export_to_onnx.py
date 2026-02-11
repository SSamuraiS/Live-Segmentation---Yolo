from ultralytics import YOLO
import sys

def export_model():
    print("🚀 Starting export of YOLO11n-seg to ONNX...")
    try:
        # Load the model
        model = YOLO("yolo11n-seg.pt")
        
        # Check if model loads
        print(f"✅ Model loaded. Classes: {model.names}")
        
        # Export
        # opset=12 is widely supported by OpenCV DNN
        success = model.export(format="onnx", opset=12, simplify=True)
        
        if success:
            print(f"✅ Export successful: {success}")
        else:
            print("❌ Export failed.")
            
    except Exception as e:
        print(f"❌ Error during export: {e}")

if __name__ == "__main__":
    export_model()

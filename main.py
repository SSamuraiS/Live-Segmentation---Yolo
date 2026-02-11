import os
import shutil
import subprocess
import sys

def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')

def print_header():
    print("========================================")
    print("   LIVE SEGMENTATION CONTROLLER")
    print("========================================")

def run_detection():
    print("\n🚀 Starting YOLO11 Live Segmentation...")
    print("   (Press ESC in the window to Stop)")
    try:
        subprocess.run([sys.executable, "detect_live.py"])
    except KeyboardInterrupt:
        print("\n🛑 Stopped.")

def run_camera_test():
    print("\n📷 Testing Camera Connection...")
    try:
        subprocess.run([sys.executable, "camera_test.py"])
    except KeyboardInterrupt:
        print("\n🛑 Stopped.")

def archive_old_files():
    print("\n🧹 Cleaning up legacy files...")
    
    # Files to move to archive
    legacy_files = [
        "live_detect_yolov8_seg.py",
        "live_detect_segment_mobilesam.py",
        "MobileNetSSD_deploy.caffemodel",
        "MobileNetSSD_deploy.prototxt",
        "mobile_sam.pt",
        "sam_vit_b.pth",
        "check_sam_models.py",
        "test_sam.py"
    ]
    
    legacy_dirs = ["MobileSAM-master"]

    if not os.path.exists("archive"):
        os.makedirs("archive")
        print("   Created 'archive/' folder.")

    count = 0
    for f in legacy_files:
        if os.path.exists(f):
            try:
                shutil.move(f, os.path.join("archive", f))
                print(f"   Moved: {f}")
                count += 1
            except Exception as e:
                print(f"   Error moving {f}: {e}")
    
    for d in legacy_dirs:
        if os.path.exists(d):
            try:
                shutil.move(d, os.path.join("archive", d))
                print(f"   Moved Folder: {d}")
                count += 1
            except Exception as e:
                print(f"   Error moving {d}: {e}")

    print(f"\n✅ Cleanup Complete. Moved {count} items to 'archive/'.")
    input("\nPress Enter to return to menu...")

def main_menu():
    while True:
        clear_screen()
        print_header()
        print("1. Start Live Detection (YOLO11 - Fast)")
        print("2. Start Open World Detection (Detect Everything)")
        print("3. Test Camera")
        print("4. Archive Legacy Files (Cleanup)")
        print("5. Exit")
        print("========================================")
        
        choice = input("Select an option (1-5): ").strip()
        
        if choice == '1':
            run_detection()
        elif choice == '2':
            run_open_world()
        elif choice == '3':
            run_camera_test()
        elif choice == '4':
            archive_old_files()
        elif choice == '5':
            print("👋 Exiting...")
            break
        else:
            input("❌ Invalid option. Press Enter...")

if __name__ == "__main__":
    main_menu()

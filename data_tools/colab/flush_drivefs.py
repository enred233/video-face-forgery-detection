from google.colab import drive

print("[flush] Calling drive.flush_and_unmount() to commit DriveFS writes & clear local cache...", flush=True)
drive.flush_and_unmount()
print("[flush] Flushed and unmounted successfully.", flush=True)

import librosa
import librosa.display
import numpy as np
import os
import cv2

def saveSlices(wav_path, output_folder):

    # ✅ ensure output folder exists
    if os.path.exists(output_folder) == False:
        os.makedirs(output_folder)

    print("Loading audio...")
    y, sr = librosa.load(wav_path, sr=None)

    print("Computing spectrogram...")
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))

    print("Shape:", S.shape)   # (freq_bins, time_slices)

    slice_count = 0

    for i in range(S.shape[1]):

        # ✅ extract one time slice (column)
        spec_slice = S[:, i]

        # ✅ normalize to 0–255 for saving as image
        img = (spec_slice / np.max(spec_slice) * 255).astype(np.uint8)

        # ✅ OpenCV expects 2D or 3D — keep as grayscale column
        img = np.expand_dims(img, axis=1)   # make it (freq_bins, 1)

        slice_count += 1
        filename = f"img{slice_count}.png"
        cv2.imwrite(os.path.join(output_folder, filename), img)

    print(f"Saved {slice_count} slices.")
    print("Done ✅")


if __name__ == "__main__":
    wav_path = "/Users/mcclelandidaewor/Documents/output.wav"       
    output_folder = "/Users/mcclelandidaewor/Documents/slices"     

    saveSlices(wav_path, output_folder)
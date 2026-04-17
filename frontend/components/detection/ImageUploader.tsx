"use client";

import { useDropzone } from "react-dropzone";
import { Upload, X, Image as ImageIcon } from "lucide-react";

interface Props {
  onFileSelect: (file: File) => void;
  onFileRemove: () => void;
  previewUrl: string;
  fileName?: string;
  fileSize?: number;
}

export default function ImageUploader({ onFileSelect, onFileRemove, previewUrl, fileName, fileSize }: Props) {
  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop: (accepted) => { if (accepted.length > 0) onFileSelect(accepted[0]); },
    accept: { "image/jpeg": [".jpg", ".jpeg"], "image/png": [".png"], "image/webp": [".webp"] },
    maxFiles: 1,
    maxSize: 10 * 1024 * 1024,
  });

  if (previewUrl) {
    return (
      <div className="relative" id="image-preview-container">
        <img src={previewUrl} alt="Preview" className="w-full rounded-xl object-contain max-h-80" />
        <button onClick={onFileRemove} id="remove-image-btn"
          className="absolute top-2 right-2 w-8 h-8 bg-red-500 hover:bg-red-600 text-white rounded-full flex items-center justify-center shadow-lg transition-all">
          <X className="w-4 h-4" />
        </button>
        <div className="mt-3 text-sm text-gray-600">
          <span className="font-medium">{fileName}</span>
          {fileSize && <span className="ml-2 text-gray-400">({(fileSize / 1024).toFixed(0)} KB)</span>}
        </div>
      </div>
    );
  }

  return (
    <div {...getRootProps()} id="image-upload-zone"
      className={`border-2 border-dashed rounded-xl p-12 text-center cursor-pointer transition-all ${isDragActive ? "border-green-500 bg-green-50" : "border-gray-300 hover:border-green-400 hover:bg-green-50/50"}`}>
      <input {...getInputProps()} id="image-upload-input" />
      <div className="flex flex-col items-center">
        <div className={`w-16 h-16 rounded-full flex items-center justify-center mb-4 ${isDragActive ? "bg-green-200" : "bg-gray-100"}`}>
          {isDragActive ? <ImageIcon className="w-8 h-8 text-green-600" /> : <Upload className="w-8 h-8 text-gray-400" />}
        </div>
        <p className="font-semibold text-gray-700 mb-1">
          {isDragActive ? "Drop your leaf image here" : "Drag & drop a leaf image"}
        </p>
        <p className="text-sm text-gray-500">or click to browse • JPG, PNG, WebP up to 10 MB</p>
      </div>
    </div>
  );
}

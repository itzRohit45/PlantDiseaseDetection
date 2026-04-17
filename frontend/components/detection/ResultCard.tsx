"use client";

import Link from "next/link";
import type { PredictionResponse, ModelPrediction } from "@/lib/types";
import { CheckCircle, AlertTriangle, Clock, Zap, ChevronRight, Layers } from "lucide-react";
import { useState } from "react";

interface Props { result: PredictionResponse; }

export default function ResultCard({ result }: Props) {
  const [activeTab, setActiveTab] = useState<"overview" | "comparative" | "pipeline" | "gradcam">("overview");
  const s = result.severity;

  const base = result.baseline_model;
  const dip = result.dip_model;

  return (
    <div className="space-y-4 animate-fade-in">
      {/* Header (Driven by Baseline Model) */}
      <div className={`rounded-2xl p-5 shadow-md ${result.is_healthy ? "bg-gradient-to-r from-green-500 to-emerald-500" : "bg-gradient-to-r from-orange-500 to-red-500"} text-white`}>
        <div className="flex items-center gap-2 mb-1">
          {result.is_healthy ? <CheckCircle className="w-6 h-6" /> : <AlertTriangle className="w-6 h-6" />}
          <span className="text-sm font-medium opacity-80">{result.crop}</span>
        </div>
        <h2 className="text-xl font-bold">{base.display_name}</h2>
        <div className="flex items-center gap-4 mt-3 text-sm flex-wrap">
          <span className="bg-white/20 px-3 py-1 rounded-full whitespace-nowrap"><Zap className="w-3.5 h-3.5 inline mr-1" />Base Conf: {base.confidence.toFixed(1)}%</span>
          <span className="bg-white/20 px-3 py-1 rounded-full whitespace-nowrap"><Layers className="w-3.5 h-3.5 inline mr-1" />DIP Conf: {dip.confidence.toFixed(1)}%</span>
          <span className="bg-white/20 px-3 py-1 rounded-full whitespace-nowrap"><Clock className="w-3.5 h-3.5 inline mr-1" />{result.inference_time_ms.toFixed(0)}ms Total</span>
        </div>
      </div>

      {/* Low Confidence Warning */}
      {result.low_confidence && (
        <div className="bg-amber-50 border-l-4 border-amber-500 rounded-lg p-4 shadow-sm">
          <div className="flex items-start gap-3">
            <AlertTriangle className="w-5 h-5 text-amber-600 mt-0.5 flex-shrink-0" />
            <div>
              <h4 className="font-semibold text-amber-800 text-sm">Low Confidence — Result may be inaccurate</h4>
              <p className="text-amber-700 text-xs mt-1">
                The baseline model is uncertain about this prediction ({base.confidence.toFixed(1)}%). 
                For best results, use standard images of the supported leaves.
              </p>
            </div>
          </div>
        </div>
      )}

      {/* Tabs */}
      <div className="bg-white rounded-xl shadow-sm border border-gray-100 overflow-hidden">
        <div className="flex border-b border-gray-100 font-medium">
          <button onClick={() => setActiveTab("overview")} className={`flex-1 py-3 text-xs sm:text-sm transition-all ${activeTab === "overview" ? "text-green-700 border-b-2 border-green-600 bg-green-50" : "text-gray-500 hover:text-gray-700"}`}>Overview</button>
          <button onClick={() => setActiveTab("comparative")} className={`flex-1 py-3 text-xs sm:text-sm transition-all ${activeTab === "comparative" ? "text-blue-700 border-b-2 border-blue-600 bg-blue-50" : "text-gray-500 hover:text-gray-700"}`}>Comparison</button>
          <button onClick={() => setActiveTab("gradcam")} className={`flex-1 py-3 text-xs sm:text-sm transition-all ${activeTab === "gradcam" ? "text-purple-700 border-b-2 border-purple-600 bg-purple-50" : "text-gray-500 hover:text-gray-700"}`}>Grad-CAM</button>
          <button onClick={() => setActiveTab("pipeline")} className={`flex-1 py-3 text-xs sm:text-sm transition-all ${activeTab === "pipeline" ? "text-emerald-700 border-b-2 border-emerald-600 bg-emerald-50" : "text-gray-500 hover:text-gray-700"}`}>Pipeline</button>
        </div>
        
        <div className="p-4">
          
          {/* TAB: OVERVIEW */}
          {activeTab === "overview" && (
            <div className="space-y-4">
              <div className="bg-gray-50 rounded-xl p-4 border border-gray-100">
                <h4 className="text-sm font-semibold text-gray-700 mb-2">Severity Assessment (Fuzzy Logic)</h4>
                <div className="flex items-center gap-4">
                  <div className="w-14 h-14 rounded-full flex items-center justify-center text-white font-bold text-lg shadow-sm" style={{ backgroundColor: s.color }}>
                    {s.grade.toFixed(1)}
                  </div>
                  <div className="flex-1">
                    <div className="font-semibold text-gray-800">{s.grade_label}</div>
                    <div className="text-sm text-gray-500">{s.percent_infection.toFixed(1)}% infection area</div>
                    <div className="mt-1 h-2 bg-gray-200 rounded-full overflow-hidden">
                      <div className="h-full rounded-full transition-all" style={{ width: `${s.percent_infection}%`, backgroundColor: s.color }} />
                    </div>
                  </div>
                </div>
              </div>
            
              <div className="text-sm space-y-3">
                <h4 className="font-semibold text-gray-800 border-b pb-1">Disease Analysis</h4>
                <p className="text-gray-700">{result.disease_info.about}</p>
                {!result.is_healthy && (
                  <>
                    <h5 className="font-semibold text-gray-800 mt-2">Recommended Treatment</h5>
                    <ul className="space-y-1 bg-green-50 p-3 rounded-lg text-green-900 border border-green-100">
                      {result.disease_info.treatment.map((t, i) => <li key={i}>• {t}</li>)}
                    </ul>
                  </>
                )}
              </div>
            </div>
          )}

          {/* TAB: COMPARATIVE (Top 3 Split) */}
          {activeTab === "comparative" && (
            <div>
              <p className="text-xs text-blue-600 bg-blue-50 p-2 rounded mb-4 font-medium border border-blue-100">
                Real-time comparative study evaluating the image across two independent neural network ensemble architectures.
              </p>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                {/* Baseline */}
                <div className="bg-gray-50 border border-gray-200 rounded-xl p-3">
                  <h4 className="text-[13px] font-bold text-gray-700 mb-3 uppercase tracking-wider text-center">Baseline Model (RAW)</h4>
                  {base.top3_predictions.map((p, i) => (
                    <div key={i} className="mb-2">
                      <div className="flex justify-between text-xs mb-1">
                        <span className="font-semibold text-gray-800 truncate pr-2">{p.display_name}</span>
                        <span className="font-bold text-blue-600 flex-shrink-0">{p.confidence.toFixed(1)}%</span>
                      </div>
                      <div className="h-1.5 bg-gray-200 rounded-full overflow-hidden">
                        <div className="h-full bg-blue-500 rounded-full transition-all" style={{ width: `${p.confidence}%` }} />
                      </div>
                    </div>
                  ))}
                </div>

                {/* DIP */}
                <div className="bg-gray-50 border border-gray-200 rounded-xl p-3">
                  <h4 className="text-[13px] font-bold text-gray-700 mb-3 uppercase tracking-wider text-center">Proposed Model (DIP)</h4>
                  {dip.top3_predictions.map((p, i) => (
                    <div key={i} className="mb-2">
                      <div className="flex justify-between text-xs mb-1">
                        <span className="font-semibold text-gray-800 truncate pr-2">{p.display_name}</span>
                        <span className="font-bold text-emerald-600 flex-shrink-0">{p.confidence.toFixed(1)}%</span>
                      </div>
                      <div className="h-1.5 bg-gray-200 rounded-full overflow-hidden">
                        <div className="h-full bg-emerald-500 rounded-full transition-all" style={{ width: `${p.confidence}%` }} />
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}

          {/* TAB: GRADCAM */}
          {activeTab === "gradcam" && (
            <div>
               <p className="text-xs text-purple-600 bg-purple-50 p-2 rounded mb-4 font-medium border border-purple-100">
                Visualizing the exact pixels each model prioritized when making its classification decision.
              </p>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                <div className="text-center bg-gray-50 p-2 rounded-lg border border-gray-100">
                  <span className="text-xs font-semibold text-gray-700 mb-2 block uppercase">Baseline (RAW)</span>
                  <img src={`data:image/png;base64,${base.gradcam_image}`} alt="Baseline Grad-CAM Heatmap" className="rounded shadow-sm mx-auto w-full object-cover aspect-square" />
                </div>
                <div className="text-center bg-gray-50 p-2 rounded-lg border border-gray-100">
                  <span className="text-xs font-semibold text-gray-700 mb-2 block uppercase">Proposed (DIP)</span>
                  <img src={`data:image/png;base64,${dip.gradcam_image}`} alt="DIP Grad-CAM Heatmap" className="rounded shadow-sm mx-auto w-full object-cover aspect-square" />
                </div>
              </div>
            </div>
          )}

          {/* TAB: PIPELINE */}
          {activeTab === "pipeline" && (
            <div>
              <p className="text-xs text-gray-500 mb-3 italic">10-step Digital Image Processing pipeline executed in {result.inference_time_ms.toFixed(0)}ms</p>
              <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
                {[
                  { step: 1, label: "Original Input", img: result.processed_images.original },
                  { step: 2, label: "Resized 256", img: result.processed_images.resized },
                  { step: 3, label: "Denoised (Med)", img: result.processed_images.denoised },
                  { step: 4, label: "HSV Space", img: result.processed_images.hsv },
                  { step: 5, label: "L*a*b* (a)", img: result.processed_images.lab_a_channel },
                  { step: 6, label: "CLAHE Enh", img: result.processed_images.enhanced },
                  { step: 7, label: "Leaf Masked", img: result.processed_images.leaf_masked },
                  { step: 8, label: "K-Means", img: result.processed_images.disease_segmented },
                  { step: 9, label: "Disease Iso", img: result.processed_images.disease_mask },
                  { step: 10, label: "NN Input", img: result.processed_images.nn_input },
                ].map((p) => (
                  <div key={p.step} className="text-center bg-gray-50 rounded p-1.5 border border-gray-100">
                    <div className="relative">
                      <img src={`data:image/png;base64,${p.img}`} alt={p.label} className="rounded w-full aspect-square object-cover shadow-sm" />
                      <span className="absolute top-0.5 left-0.5 bg-green-600 text-white text-[9px] font-bold w-4 h-4 rounded-full flex items-center justify-center">{p.step}</span>
                    </div>
                    <span className="text-[10px] font-semibold text-gray-700 mt-1 block truncate px-1">{p.label}</span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>

      <Link href={`/diseases/${base.disease_key}`}
        className="block bg-green-50 border border-green-100 rounded-xl p-4 text-center text-green-700 font-semibold hover:bg-green-100 hover:border-green-200 transition-all shadow-sm">
        Extensive Knowledge Base Entry <ChevronRight className="w-4 h-4 inline" />
      </Link>
    </div>
  );
}

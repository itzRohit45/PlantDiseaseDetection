"use client";

import { motion } from "framer-motion";
import { Brain, GitBranch, Database, Layers, BarChart3, Sparkles, Users, Github } from "lucide-react";

const pipeline = [
  { step: 1, name: "Image Acquisition", desc: "Load raw image via OpenCV/PIL" },
  { step: 2, name: "Resize", desc: "Normalize to 256×256 px" },
  { step: 3, name: "Denoise", desc: "Non-local means denoising" },
  { step: 4, name: "Color Conversion", desc: "RGB → HSV / LAB color spaces" },
  { step: 5, name: "CLAHE Enhancement", desc: "Contrast-limited adaptive histogram equalization" },
  { step: 6, name: "Leaf Masking", desc: "HSV-based green masking to isolate leaf" },
  { step: 7, name: "K-Means Segmentation", desc: "Segment diseased regions (K=4 clusters)" },
  { step: 8, name: "Disease Isolation", desc: "Generate binary mask separating healthy vs infected regions" },
  { step: 9, name: "Severity Calculation", desc: "Percent infection from lesion area ratio" },
  { step: 10, name: "Model Input Preparation", desc: "Resize to 224×224, normalize to [0,1]" },
];

const team = [
  { name: "Rohit Kumar", role: "Project Lead" },
  { name: "Jovan Moris", role: "Developer" },
  { name: "Sarvesh", role: "Developer" },
  { name: "Praneeth", role: "Developer" },
  { name: "Kishore", role: "Developer" },
];

export default function AboutPage() {
  return (
    <div className="min-h-screen bg-gradient-to-b from-green-50 to-white py-10">
      <div className="max-w-5xl mx-auto px-4">
        <h1 className="font-heading text-3xl md:text-4xl font-bold text-center text-gray-900 mb-2">About PlantGuard AI</h1>
        <p className="text-center text-gray-600 mb-12 max-w-2xl mx-auto">A research-grade plant disease detection system extending the IJSER 2020 paper with dual-model comparative evaluation, explainable AI, and a modern web interface.</p>

        {/* Architecture Overview */}
        <motion.div initial={{ opacity: 0, y: 20 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }}
          className="bg-white rounded-2xl shadow-md p-8 border border-gray-100 mb-10">
          <h2 className="font-heading text-2xl font-bold text-gray-900 mb-6 flex items-center gap-3"><Layers className="w-7 h-7 text-green-600" /> System Architecture</h2>
          <div className="grid md:grid-cols-3 gap-6">
            {[
              { icon: <Database className="w-8 h-8" />, title: "ML Pipeline", items: ["10-step DIP Pipeline", "Dual Model Execution (RAW vs DIP)", "Grad-CAM Visualization", "Fuzzy Logic Severity Grading"] },
              { icon: <GitBranch className="w-8 h-8" />, title: "Backend (FastAPI)", items: ["RESTful API endpoints", "Image preprocessing service", "Disease info database (38 classes)", "Health monitoring"] },
              { icon: <Sparkles className="w-8 h-8" />, title: "Frontend (Next.js 14)", items: ["Framer Motion animations", "Responsive Tailwind CSS", "Comparative Results UI", "Real-time analysis UI"] },
            ].map((col, i) => (
              <div key={i} className="bg-gray-50 rounded-xl p-5">
                <div className="text-green-600 mb-3">{col.icon}</div>
                <h3 className="font-bold text-gray-900 mb-3">{col.title}</h3>
                <ul className="space-y-1.5">{col.items.map((item, j) => <li key={j} className="text-sm text-gray-600">• {item}</li>)}</ul>
              </div>
            ))}
          </div>
        </motion.div>

        {/* DIP Pipeline */}
        <motion.div initial={{ opacity: 0, y: 20 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }}
          className="bg-white rounded-2xl shadow-md p-8 border border-gray-100 mb-10">
          <h2 className="font-heading text-2xl font-bold text-gray-900 mb-6 flex items-center gap-3"><Brain className="w-7 h-7 text-green-600" /> 10-Step DIP Pipeline</h2>
          <div className="grid sm:grid-cols-2 gap-3">
            {pipeline.map((p) => (
              <div key={p.step} className="flex items-start gap-3 p-3 rounded-lg hover:bg-green-50 transition-all">
                <span className="w-8 h-8 bg-green-600 text-white rounded-lg flex items-center justify-center text-sm font-bold flex-shrink-0">{p.step}</span>
                <div>
                  <div className="font-semibold text-gray-800 text-sm">{p.name}</div>
                  <div className="text-xs text-gray-500">{p.desc}</div>
                </div>
              </div>
            ))}
          </div>
        </motion.div>

        {/* Research Reference */}
        <motion.div initial={{ opacity: 0, y: 20 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }}
          className="bg-white rounded-2xl shadow-md p-8 border border-gray-100 mb-10">
          <h2 className="font-heading text-2xl font-bold text-gray-900 mb-4 flex items-center gap-3"><BarChart3 className="w-7 h-7 text-green-600" /> Research Foundation</h2>
          <blockquote className="border-l-4 border-green-500 pl-4 text-gray-700 italic mb-4">
            &quot;Analysis of Diseased Leaf Images using Digital Image Processing Techniques and SVM Classifier and Disease Severity Measurements using Fuzzy Logic&quot;
            — IJSER, Volume 11, Issue 8, August 2020, Alakananda Mukherjee, IIEST Shibpur.
          </blockquote>
          <h3 className="font-semibold text-gray-900 mb-3">Our Extensions</h3>
          <div className="grid sm:grid-cols-2 gap-3">
            {[
              { from: "SVM Classifier", to: "Dual-Engine CNN Comparison" },
              { from: "2 Potato Diseases", to: "38 Classes, 14 Crops" },
              { from: "No Explainability", to: "Grad-CAM Visualization" },
              { from: "No Web Interface", to: "Full-Stack Next.js + FastAPI" },
            ].map((ext, i) => (
              <div key={i} className="flex items-center gap-2 bg-gray-50 rounded-lg p-3">
                <span className="text-red-500 text-sm line-through">{ext.from}</span>
                <span className="text-green-700 font-medium text-sm">→ {ext.to}</span>
              </div>
            ))}
          </div>
        </motion.div>

        {/* Team */}
        <motion.div initial={{ opacity: 0, y: 20 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }}
          className="bg-white rounded-2xl shadow-md p-8 border border-gray-100">
          <h2 className="font-heading text-2xl font-bold text-gray-900 mb-6 flex items-center gap-3"><Users className="w-7 h-7 text-green-600" /> Team</h2>
          <div className="flex flex-wrap justify-between gap-4">
            {team.map((t) => (
              <div key={t.name} className="bg-green-50 rounded-xl p-4 text-center min-w-[140px] flex-1">
                <div className="w-12 h-12 bg-green-200 rounded-full flex items-center justify-center mx-auto mb-2 text-green-800 font-bold text-lg">{t.name[0]}</div>
                <div className="font-semibold text-gray-800">{t.name}</div>
                <div className="text-xs text-gray-500">{t.role}</div>
              </div>
            ))}
          </div>
        </motion.div>
      </div>
    </div>
  );
}

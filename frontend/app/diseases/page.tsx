"use client";

import { useState, useEffect } from "react";
import { motion } from "framer-motion";
import { Search } from "lucide-react";
import DiseaseCard from "@/components/diseases/DiseaseCard";
import CropFilter from "@/components/diseases/CropFilter";
import { getAllDiseases } from "@/lib/api";
import type { DiseaseInfo } from "@/lib/types";

export default function DiseasesPage() {
  const [diseases, setDiseases] = useState<DiseaseInfo[]>([]);
  const [search, setSearch] = useState("");
  const [selectedCrop, setSelectedCrop] = useState("All");
  const [statusFilter, setStatusFilter] = useState<"All" | "Diseased" | "Healthy">("All");
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    getAllDiseases().then((data) => { setDiseases(data); setLoading(false); }).catch(() => setLoading(false));
  }, []);

  const crops = ["All", ...Array.from(new Set(diseases.map((d) => d.crop))).sort()];

  const filtered = diseases.filter((d) => {
    if (search && !d.display_name.toLowerCase().includes(search.toLowerCase())) return false;
    if (selectedCrop !== "All" && d.crop !== selectedCrop) return false;
    if (statusFilter === "Diseased" && d.is_healthy) return false;
    if (statusFilter === "Healthy" && !d.is_healthy) return false;
    return true;
  });

  return (
    <div className="min-h-screen bg-gradient-to-b from-green-50 to-white py-10">
      <div className="max-w-7xl mx-auto px-4">
        <h1 className="font-heading text-3xl md:text-4xl font-bold text-center text-gray-900 mb-2">Disease Library</h1>
        <p className="text-center text-gray-600 mb-8">Browse all 38 disease classes across 14 crops</p>

        {/* Search */}
        <div className="max-w-xl mx-auto mb-6 relative">
          <Search className="absolute left-4 top-3.5 w-5 h-5 text-gray-400" />
          <input type="text" placeholder="Search diseases..." value={search} onChange={(e) => setSearch(e.target.value)}
            className="w-full pl-12 pr-4 py-3 rounded-xl border border-gray-200 focus:border-green-500 focus:ring-2 focus:ring-green-200 outline-none transition-all bg-white" />
        </div>

        {/* Filters */}
        <div className="mb-4"><CropFilter crops={crops} selected={selectedCrop} onSelect={setSelectedCrop} /></div>

        <div className="flex justify-center gap-2 mb-8">
          {(["All", "Diseased", "Healthy"] as const).map((s) => (
            <button key={s} onClick={() => setStatusFilter(s)}
              className={`px-4 py-2 rounded-lg text-sm font-medium transition-all ${statusFilter === s ? "bg-green-600 text-white" : "bg-white text-gray-600 hover:bg-gray-100 border border-gray-200"}`}>
              {s}
            </button>
          ))}
        </div>

        <p className="text-center text-sm text-gray-500 mb-6">Showing {filtered.length} of {diseases.length} diseases</p>

        {loading ? (
          <div className="text-center py-20 text-gray-500">Loading diseases...</div>
        ) : (
          <div className="grid sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-6">
            {filtered.map((d, i) => (
              <motion.div key={d.class_name} initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: i * 0.03 }}>
                <DiseaseCard disease={d} />
              </motion.div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

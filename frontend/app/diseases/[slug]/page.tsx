"use client";

import { useState, useEffect } from "react";
import { useParams } from "next/navigation";
import Link from "next/link";
import { ArrowLeft, AlertCircle, CheckCircle, ChevronRight, Bug, Shield, Pill } from "lucide-react";
import { getDisease, getAllDiseases } from "@/lib/api";
import type { DiseaseInfo } from "@/lib/types";

export default function DiseaseDetailPage() {
  const params = useParams();
  const slug = params.slug as string;
  const [disease, setDisease] = useState<DiseaseInfo | null>(null);
  const [related, setRelated] = useState<DiseaseInfo[]>([]);
  const [tab, setTab] = useState<"about" | "symptoms" | "treatment" | "prevention">("about");
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    getDisease(slug).then((d) => { setDisease(d); setLoading(false); }).catch(() => setLoading(false));
    getAllDiseases().then((all) => {
      const crop = all.find((d) => d.class_name === slug)?.crop;
      setRelated(all.filter((d) => d.crop === crop && d.class_name !== slug));
    }).catch(() => {});
  }, [slug]);

  if (loading) return <div className="min-h-screen flex items-center justify-center text-gray-500">Loading...</div>;
  if (!disease) return <div className="min-h-screen flex items-center justify-center text-gray-500">Disease not found</div>;

  const tabs = [
    { key: "about" as const, label: "About" },
    { key: "symptoms" as const, label: "Symptoms" },
    { key: "treatment" as const, label: "Treatment" },
    { key: "prevention" as const, label: "Prevention" },
  ];

  return (
    <div className="min-h-screen bg-gradient-to-b from-green-50 to-white py-10">
      <div className="max-w-5xl mx-auto px-4">
        {/* Breadcrumb */}
        <div className="flex items-center gap-2 text-sm text-gray-500 mb-6">
          <Link href="/" className="hover:text-green-600">Home</Link>
          <ChevronRight className="w-4 h-4" />
          <Link href="/diseases" className="hover:text-green-600">Diseases</Link>
          <ChevronRight className="w-4 h-4" />
          <span className="text-gray-700">{disease.crop}</span>
          <ChevronRight className="w-4 h-4" />
          <span className="text-gray-900 font-medium">{disease.display_name}</span>
        </div>

        <Link href="/diseases" className="inline-flex items-center gap-2 text-green-600 hover:text-green-700 mb-6 font-medium">
          <ArrowLeft className="w-4 h-4" /> Back to Library
        </Link>

        <div className="grid lg:grid-cols-3 gap-8">
          {/* Main content */}
          <div className="lg:col-span-2">
            <div className={`rounded-2xl p-6 mb-6 ${disease.is_healthy ? "bg-green-100 border border-green-200" : "bg-orange-50 border border-orange-200"}`}>
              <div className="text-sm font-medium text-gray-500 mb-1">{disease.crop}</div>
              <h1 className="font-heading text-2xl md:text-3xl font-bold text-gray-900 mb-1">{disease.display_name}</h1>
              {!disease.is_healthy && <p className="text-sm italic text-gray-600">{disease.scientific_name}</p>}
            </div>

            {/* Tabs */}
            <div className="flex gap-1 bg-gray-100 rounded-xl p-1 mb-6">
              {tabs.map((t) => (
                <button key={t.key} onClick={() => setTab(t.key)}
                  className={`flex-1 py-2.5 rounded-lg text-sm font-medium transition-all ${tab === t.key ? "bg-white shadow text-green-700" : "text-gray-500 hover:text-gray-700"}`}>
                  {t.label}
                </button>
              ))}
            </div>

            <div className="bg-white rounded-2xl shadow-md p-6 border border-gray-100">
              {tab === "about" && (
                <div className="space-y-4">
                  <p className="text-gray-700 leading-relaxed">{disease.about}</p>
                  {!disease.is_healthy && (
                    <>
                      <div><h4 className="font-semibold text-gray-900 mb-1">Causes</h4><p className="text-gray-600">{disease.causes}</p></div>
                      <div><h4 className="font-semibold text-gray-900 mb-1">Conditions</h4><p className="text-gray-600">{disease.conditions}</p></div>
                      <div><h4 className="font-semibold text-gray-900 mb-1">Spread Mechanism</h4><p className="text-gray-600">{disease.spread_mechanism}</p></div>
                      <div><h4 className="font-semibold text-gray-900 mb-1">Recovery Time</h4><p className="text-gray-600">{disease.recovery_time}</p></div>
                    </>
                  )}
                </div>
              )}
              {tab === "symptoms" && (
                <ul className="space-y-3">
                  {disease.symptoms.map((s, i) => (
                    <li key={i} className="flex items-start gap-3">
                      <AlertCircle className="w-5 h-5 text-orange-500 mt-0.5 flex-shrink-0" />
                      <span className="text-gray-700">{s}</span>
                    </li>
                  ))}
                </ul>
              )}
              {tab === "treatment" && (
                <ol className="space-y-3">
                  {disease.treatment.map((t, i) => (
                    <li key={i} className="flex items-start gap-3">
                      <span className="w-6 h-6 bg-green-100 text-green-700 rounded-full flex items-center justify-center text-xs font-bold flex-shrink-0">{i + 1}</span>
                      <span className="text-gray-700">{t}</span>
                    </li>
                  ))}
                </ol>
              )}
              {tab === "prevention" && (
                <ul className="space-y-3">
                  {disease.prevention.map((p, i) => (
                    <li key={i} className="flex items-start gap-3">
                      <CheckCircle className="w-5 h-5 text-green-500 mt-0.5 flex-shrink-0" />
                      <span className="text-gray-700">{p}</span>
                    </li>
                  ))}
                </ul>
              )}
            </div>

            {/* Pesticide Box */}
            {!disease.is_healthy && disease.pesticide.name !== "None required" && (
              <div className="mt-6 bg-amber-50 rounded-2xl p-6 border border-amber-200">
                <h4 className="font-semibold text-amber-800 mb-3 flex items-center gap-2"><Pill className="w-5 h-5" /> Pesticide Recommendation</h4>
                <div className="grid sm:grid-cols-2 gap-3 text-sm">
                  <div><span className="font-medium text-gray-700">Name:</span> <span className="text-gray-600">{disease.pesticide.name}</span></div>
                  <div><span className="font-medium text-gray-700">Dosage:</span> <span className="text-gray-600">{disease.pesticide.dosage}</span></div>
                  <div><span className="font-medium text-gray-700">Frequency:</span> <span className="text-gray-600">{disease.pesticide.frequency}</span></div>
                  <div><span className="font-medium text-gray-700">Caution:</span> <span className="text-red-600">{disease.pesticide.caution}</span></div>
                </div>
              </div>
            )}
          </div>

          {/* Sidebar — Related diseases */}
          <div>
            <div className="bg-white rounded-2xl shadow-md p-6 border border-gray-100 sticky top-24">
              <h3 className="font-heading font-bold text-gray-900 mb-4">Related Diseases ({disease.crop})</h3>
              {related.length === 0 ? (
                <p className="text-sm text-gray-500">No other diseases for this crop.</p>
              ) : (
                <div className="space-y-3">
                  {related.map((r) => (
                    <Link key={r.class_name} href={`/diseases/${r.class_name}`}
                      className="block p-3 rounded-xl hover:bg-green-50 transition-all border border-gray-100">
                      <div className="font-medium text-gray-800 text-sm">{r.display_name}</div>
                      <div className="text-xs text-gray-500 italic">{r.scientific_name}</div>
                    </Link>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

import { useCallback, useEffect, useState } from "react";
import { Navigate, Route, Routes } from "react-router-dom";
import AppShell from "./components/AppShell.jsx";
import { api } from "./services/api.js";
import DashboardPage from "./pages/DashboardPage.jsx";
import DocumentsPage from "./pages/DocumentsPage.jsx";
import HistoryPage from "./pages/HistoryPage.jsx";
import NewAnalysisPage from "./pages/NewAnalysisPage.jsx";
import AnalysisResultPage from "./pages/AnalysisResultPage.jsx";
import ComparisonPage from "./pages/ComparisonPage.jsx";
import PolicyAnalysisPage from "./pages/PolicyAnalysisPage.jsx";
import PolicyAnalysisDetailPage from "./pages/PolicyAnalysisDetailPage.jsx";

export default function App() {
  const [documents, setDocuments] = useState([]);
  const [documentsStatus, setDocumentsStatus] = useState("loading");
  const [documentsError, setDocumentsError] = useState("");
  const [analyses, setAnalyses] = useState([]);
  const [analysesStatus, setAnalysesStatus] = useState("loading");
  const [analysesError, setAnalysesError] = useState("");
  const [apiStatus, setApiStatus] = useState("checking");

  const refreshDocuments = useCallback(async () => {
    setDocumentsStatus("loading");
    setDocumentsError("");
    try {
      const data = await api.listDocuments();
      if (!Array.isArray(data)) throw new Error("The documents endpoint returned an unexpected response.");
      setDocuments(data);
      setDocumentsStatus("ready");
      return data;
    } catch (error) {
      setDocumentsError(error.message);
      setDocumentsStatus("error");
      return null;
    }
  }, []);

  const refreshAnalyses = useCallback(async () => {
    setAnalysesStatus("loading");
    setAnalysesError("");
    try {
      const data = await api.listPolicyAnalyses();
      if (!Array.isArray(data)) throw new Error("The analysis history endpoint returned an unexpected response.");
      setAnalyses(data);
      setAnalysesStatus("ready");
      return data;
    } catch (error) {
      setAnalysesError(error.message);
      setAnalysesStatus("error");
      return null;
    }
  }, []);

  useEffect(() => {
    refreshDocuments();
    refreshAnalyses();
    api.health().then(() => setApiStatus("online")).catch(() => setApiStatus("offline"));
  }, [refreshDocuments, refreshAnalyses]);

  const documentContext = {
    documents, documentsStatus, documentsError, refreshDocuments,
    analyses, analysesStatus, analysesError, refreshAnalyses,
  };

  return (
    <Routes>
      <Route element={<AppShell apiStatus={apiStatus} documentContext={documentContext} />}>
        <Route index element={<DashboardPage />} />
        <Route path="documents" element={<DocumentsPage />} />
        <Route path="analysis/new" element={<PolicyAnalysisPage />} />
        <Route path="analysis/requirement" element={<NewAnalysisPage />} />
        <Route path="analysis/result" element={<AnalysisResultPage />} />
        <Route path="analysis/batches/:analysisId" element={<PolicyAnalysisDetailPage />} />
        <Route path="analysis/batches/:analysisId/findings/:findingId" element={<ComparisonPage />} />
        <Route path="analysis/compare" element={<ComparisonPage />} />
        <Route path="history" element={<HistoryPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Route>
    </Routes>
  );
}
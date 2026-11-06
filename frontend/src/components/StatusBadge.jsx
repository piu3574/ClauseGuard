import { Check, CircleHelp, ShieldAlert } from "lucide-react";

const verdictMeta = {
  COMPLIANT: { label: "Compliant", className: "status-compliant", Icon: Check },
  PARTIAL: { label: "Partial", className: "status-review", Icon: CircleHelp },
  NEEDS_REVIEW: { label: "Needs review", className: "status-review", Icon: CircleHelp },
  NON_COMPLIANT: { label: "Non-compliant", className: "status-noncompliant", Icon: ShieldAlert },
};

export default function StatusBadge({ verdict }) {
  const meta = verdictMeta[verdict] || {
    label: verdict || "Unknown status",
    className: "status-unknown",
    Icon: CircleHelp,
  };
  const { Icon } = meta;

  return (
    <span className={`status-badge ${meta.className}`}>
      <Icon aria-hidden="true" size={14} strokeWidth={2.2} />
      <span>{meta.label}</span>
    </span>
  );
}
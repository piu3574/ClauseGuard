import { AlertCircle, CheckCircle2, Info } from "lucide-react";

const variants = {
  error: { Icon: AlertCircle, className: "notice-error" },
  success: { Icon: CheckCircle2, className: "notice-success" },
  info: { Icon: Info, className: "notice-info" },
};

export default function Notice({ variant = "info", children, onDismiss }) {
  const config = variants[variant] || variants.info;
  const { Icon } = config;

  return (
    <div className={`notice ${config.className}`} role={variant === "error" ? "alert" : "status"}>
      <Icon aria-hidden="true" size={18} />
      <div className="min-w-0 flex-1">{children}</div>
      {onDismiss && (
        <button className="icon-button notice-dismiss" type="button" aria-label="Dismiss message" onClick={onDismiss}>
          <span aria-hidden="true">×</span>
        </button>
      )}
    </div>
  );
}
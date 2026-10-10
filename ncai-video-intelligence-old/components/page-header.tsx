export function PageHeader({
  title,
  subtitle,
  actions,
}: {
  title: string;
  subtitle?: string;
  actions?: React.ReactNode;
}) {
  return (
    <div className="flex items-start justify-between gap-6 px-8 pt-8 pb-6">
      <div>
        <h1 className="text-[22px] font-semibold text-ink tracking-[-0.01em]">
          {title}
        </h1>
        {subtitle && (
          <p className="mt-1.5 text-sm text-ink-muted max-w-xl">{subtitle}</p>
        )}
      </div>
      {actions && <div className="flex items-center gap-3 shrink-0">{actions}</div>}
    </div>
  );
}

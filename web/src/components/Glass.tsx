import type { ElementType, ReactNode } from 'react'

export function Glass({ as: Tag = 'div', className = '', children }:
  { as?: ElementType; className?: string; children: ReactNode }) {
  return <Tag className={`glass p-5 sm:p-6 ${className}`}>{children}</Tag>
}

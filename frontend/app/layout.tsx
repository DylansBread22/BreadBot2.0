import './style.css';
import type { ReactNode } from 'react';
export const metadata={title:'ETH Trading Terminal',description:'Private Kalshi ETH 15-minute trading terminal'};
export default function RootLayout({children}:{children:ReactNode}){return <html lang="en"><body>{children}</body></html>}

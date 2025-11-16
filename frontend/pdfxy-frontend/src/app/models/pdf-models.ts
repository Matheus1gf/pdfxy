export interface Point {
  X: number;
  Y: number;
}

export interface FieldElement {
  key: string;
  point: Point;
  width?: number;
  height?: number;
  confidence?: number;
  field_type?: string;
  label_text?: string;
  context?: string;
}

export interface PDFPage {
  page: number;
  elements: FieldElement[];
}

export interface PDFMapping {
  numpages: number;
  pages: PDFPage[];
  created_at?: string;
  file_name?: string;
}

export interface ProcessingStats {
  total_pages: number;
  pages_with_fields: number;
  total_fields: number;
  processing_time?: number;
  success: boolean;
  error_message?: string;
}

export interface APIResponse {
  success: boolean;
  message: string;
  data?: PDFMapping;
  stats?: ProcessingStats;
  download_url?: string;
}

export interface SystemStats {
  total_processed: number;
  total_uploads: number;
  ai_available: boolean;
  upload_folder_size?: number;
  output_folder_size?: number;
  error?: string;
}

export interface HealthCheck {
  status: string;
  ai_mapper: boolean;
  upload_folder: boolean;
  output_folder: boolean;
  timestamp: string;
  error?: string;
}

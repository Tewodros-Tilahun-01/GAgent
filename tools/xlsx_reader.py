"""Read Excel files and return their content as formatted tables."""

from pathlib import Path
from langchain_core.tools import tool


@tool
def xlsx_reader(file_name: str) -> str:
    """Read an Excel file and return its content as a formatted table.
    
    Args:
        file_name: Name of the Excel file (e.g., '7bd855d8-463d-4ed5-93ca-5fe35145f733.xlsx')
    
    Returns:
        Formatted table data from all sheets, or an error message.
    """
    try:
        import openpyxl
    except ImportError:
        return "Error: openpyxl library is not installed. Run: pip install openpyxl"
    
    # Try to find the file in the current directory
    file_path = Path(file_name)
    if not file_path.exists():
        # Try looking in common locations
        possible_paths = [
            Path.cwd() / file_name,
            Path.cwd() / "attachments" / file_name,
            Path.cwd() / "files" / file_name,
        ]
        for path in possible_paths:
            if path.exists():
                file_path = path
                break
        else:
            return f"Error: File '{file_name}' not found in current directory or common subdirectories."
    
    try:
        workbook = openpyxl.load_workbook(file_path, data_only=True)
        output_parts = []
        
        for sheet_name in workbook.sheetnames:
            sheet = workbook[sheet_name]
            output_parts.append(f"Sheet: {sheet_name}")
            output_parts.append("=" * 60)
            
            rows_data = []
            for row in sheet.iter_rows(values_only=True):
                # Skip completely empty rows
                if all(cell is None or cell == "" for cell in row):
                    continue
                rows_data.append(row)
            
            if not rows_data:
                output_parts.append("(empty sheet)")
                output_parts.append("")
                continue
            
            # Format as table
            for row in rows_data[:100]:  # Limit to 100 rows per sheet
                formatted_row = " | ".join(str(cell) if cell is not None else "" for cell in row)
                output_parts.append(formatted_row)
            
            if len(rows_data) > 100:
                output_parts.append(f"... ({len(rows_data) - 100} more rows)")
            
            output_parts.append("")
        
        return "\n".join(output_parts)
        
    except Exception as exc:
        return f"Error reading Excel file: {exc}"

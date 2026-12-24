"""Parse and analyze operation tables for mathematical properties."""

from langchain_core.tools import tool


@tool
def table_calculator(table_text: str, property_check: str = "commutative") -> str:
    """Parse an operation table and check mathematical properties.
    
    Args:
        table_text: Markdown table defining an operation on a set
        property_check: Property to check ('commutative', 'associative', 'identity')
    
    Returns:
        Analysis result with counter-examples if property fails.
    """
    try:
        lines = [line.strip() for line in table_text.strip().split("\n") if line.strip()]
        
        # Parse the table
        # Expected format: |*|a|b|c|...
        if not lines or not lines[0].startswith("|"):
            return "Error: Table must be in markdown format starting with |"
        
        # First row contains column headers
        header_parts = [p.strip() for p in lines[0].split("|") if p.strip()]
        if len(header_parts) < 2:
            return "Error: Invalid table format"
        
        operation_symbol = header_parts[0]
        elements = header_parts[1:]
        
        # Skip separator line (---|---|---)
        data_lines = [line for line in lines[1:] if not line.replace("|", "").replace("-", "").strip() == ""]
        
        # Parse operation table
        operation_table = {}
        for line in data_lines:
            parts = [p.strip() for p in line.split("|") if p.strip()]
            if len(parts) < 2:
                continue
            row_element = parts[0]
            for col_idx, result in enumerate(parts[1:]):
                if col_idx < len(elements):
                    operation_table[(row_element, elements[col_idx])] = result
        
        # Check commutative property
        if property_check == "commutative":
            counter_examples = set()
            for (a, b), result_ab in operation_table.items():
                result_ba = operation_table.get((b, a))
                if result_ba is not None and result_ab != result_ba:
                    counter_examples.add(a)
                    counter_examples.add(b)
            
            if counter_examples:
                sorted_examples = sorted(counter_examples)
                return f"Not commutative. Counter-example elements: {', '.join(sorted_examples)}"
            else:
                return "The operation is commutative."
        
        # Check for identity element
        elif property_check == "identity":
            for candidate in elements:
                is_identity = True
                for elem in elements:
                    # Check e * a = a and a * e = a
                    if operation_table.get((candidate, elem)) != elem or \
                       operation_table.get((elem, candidate)) != elem:
                        is_identity = False
                        break
                if is_identity:
                    return f"Identity element: {candidate}"
            return "No identity element found."
        
        else:
            return f"Property check '{property_check}' not implemented yet."
            
    except Exception as exc:
        return f"Error analyzing table: {exc}"

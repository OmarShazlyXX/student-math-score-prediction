import sys
from src.logger import logging


def error_message_detail(error, error_detail: sys):
    """
    Generate detailed error message with file name and line number
    
    Args:
        error: The error object
        error_detail: sys module to extract exception info
    
    Returns:
        str: Formatted error message with file, line number and error details
    """
    _, _, exc_tb = error_detail.exc_info()
    file_name = exc_tb.tb_frame.f_code.co_filename
    line_number = exc_tb.tb_lineno
    
    error_message = "Error occurred in python script name [{0}] line number [{1}] error message [{2}]".format(
        file_name, line_number, str(error)
    )
    
    return error_message


class CustomException(Exception):
    """
    Custom Exception class for ML project with detailed error tracking
    """
    
    def __init__(self, error_message, error_detail: sys):
        """
        Initialize custom exception with detailed error information
        
        Args:
            error_message: The error message
            error_detail: sys module to extract exception traceback
        """
        super().__init__(error_message)
        self.error_message = error_message_detail(error_message, error_detail=error_detail)
    
    def __str__(self):
        """Return the detailed error message"""
        return self.error_message

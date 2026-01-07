// Modularized JS for MovieFlix UI interactions

document.addEventListener('DOMContentLoaded', function() {
    initFilterFormAutoSubmit();
    initSmoothScrolling();
    initMovieCardLoadingAnimation();
    initImageLazyLoadingFallback();
    initSearchBoxEnhancements();
});

// Auto-submit filter form when any select changes
function initFilterFormAutoSubmit() {
    const filterForm = document.getElementById('filter-form');
    const filterSelects = document.querySelectorAll('#filter-form select');
    
    if (filterForm && filterSelects.length > 0) {
        filterSelects.forEach(select => {
            select.addEventListener('change', function() {
                filterForm.submit();
            });
        });
    }
}

// Smooth scrolling for anchor links
function initSmoothScrolling() {
    const anchorLinks = document.querySelectorAll('a[href^="#"]');
    anchorLinks.forEach(link => {
        link.addEventListener('click', function(e) {
            e.preventDefault();
            const targetId = this.getAttribute('href').substring(1);
            const targetElement = document.getElementById(targetId);
            
            if (targetElement) {
                targetElement.scrollIntoView({
                    behavior: 'smooth',
                    block: 'start'
                });
            }
        });
    });
}

// Loading animation on movie cards when clicked
function initMovieCardLoadingAnimation() {
    const movieCards = document.querySelectorAll('.movie-card');
    movieCards.forEach(card => {
        card.addEventListener('click', function() {
            this.style.opacity = '0.7';
        });
    });
}

// Image lazy loading fallback with placeholder display
function initImageLazyLoadingFallback() {
    const images = document.querySelectorAll('img[src*="image.tmdb.org"]');
    images.forEach(img => {
        img.addEventListener('error', function() {
            this.style.display = 'none';
            const placeholder = this.nextElementSibling || this.parentElement.querySelector('.movie-poster');
            if (placeholder) {
                placeholder.style.display = 'flex';
            }
        });
    });
}

// Search box enhancements: debounce input and clear on Escape key
function initSearchBoxEnhancements() {
    const searchBox = document.querySelector('.search-box');
    if (searchBox) {
        searchBox.addEventListener('input', function() {
            clearTimeout(this.searchTimeout);
            this.searchTimeout = setTimeout(() => {
                console.log('Search input:', this.value);
                // Implement search suggestions if needed
            }, 300);
        });
        
        searchBox.addEventListener('keyup', function(e) {
            if (e.key === 'Escape') {
                this.value = '';
            }
        });
    }
}
